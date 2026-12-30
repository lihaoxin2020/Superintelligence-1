import numpy as np
import pytest
import torch
from torch.nn import functional as F

from climb.varlen import EOS, Segments, offsets, packed_masks


def test_offsets_respect_rows_final_padding_and_adjacent_eos():
    ids = np.array([1, EOS, EOS, 2, EOS, 3, 4, 5, 6, 7, EOS], dtype="<u2")
    assert offsets(ids, 3, 5).tolist() == [0, 2, 3, 5, 10, 11, 15]
    assert offsets(ids, 3, 5, 4).tolist() == [0, 2, 3, 5, 10, 11, 15, 15, 15]
    pairs = list(packed_masks(np.append(ids, np.uint16(EOS)), 0, 11, 2, 5, 4, "cpu", 4))
    assert len(pairs) == 2
    assert pairs[0][0].cu.tolist() == [0, 2, 3, 5, 10]
    assert pairs[1][1].cu.tolist() == [0, 1, 5, 10, 10]
    assert pairs[1][0].cu is pairs[1][1].cu
    assert pairs[0][0].left == -1 and pairs[0][1].left == 3
    with pytest.raises(ValueError):
        offsets(ids, 2, 5)
    with pytest.raises(ValueError):
        list(packed_masks(ids, 0, 11, 2, 5, 4, "cpu", 4))


def test_random_boundaries_preserve_causality_and_local_window():
    rng = np.random.default_rng(17)
    for width in [1, 7, 21]:
        for _ in range(8):
            ids = np.where(rng.random((4, 21)) < 0.25, EOS, 9)
            reference = np.zeros((ids.size, ids.size), dtype=bool)
            for j, token in enumerate(ids.flatten()):
                if j % 21 == 0 or ids.flat[j - 1] == EOS:
                    first = j
                reference[j, max(first, j - width + 1) : j + 1] = True
            cu = offsets(ids.flatten(), 4, 21, 13)
            pos = np.arange(ids.size)
            groups = np.searchsorted(cu, pos, side="right")
            dist = pos[:, None] - pos[None, :]
            result = (groups[:, None] == groups[None, :]) & (dist >= 0) & (dist < width)
            np.testing.assert_array_equal(result, reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires flash attention")
@pytest.mark.parametrize("left", [-1, 31])
def test_cuda_forward_and_gradients_against_dense_attention(left):
    torch.manual_seed(47)
    device = "cuda"
    ids = np.full(3 * 128, 7)
    ids[[0, 31, 57, 127, 254, 255, 271, 272]] = EOS
    cu = offsets(ids, 3, 128, 16)
    mask = Segments(torch.tensor(cu, device=device), left)
    values = [
        torch.randn(3, h, 128, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
        for h in [8, 2, 2]
    ]
    result = mask.attend_documents(*values)
    groups = torch.tensor(
        np.searchsorted(cu, np.arange(len(ids)), side="right").reshape(3, 128), device=device
    )
    pos = torch.arange(128, device=device)
    dist = pos[:, None] - pos[None, :]
    valid = (groups[:, :, None] == groups[:, None, :]) & (dist >= 0)
    if left >= 0:
        valid = valid & (dist <= left)
    q, k, v = (x.float() for x in values)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        target = F.scaled_dot_product_attention(q, k, v, valid[:, None], enable_gqa=True)
    upstream = torch.randn_like(result)
    seen = torch.autograd.grad(result, values, upstream)
    ref = torch.autograd.grad(target, values, upstream.float())
    for got, expected in zip([result, *seen], [target, *ref], strict=True):
        assert torch.isfinite(got).all()
        assert (got.float() - expected.float()).norm() / expected.float().norm() < 0.012
        torch.testing.assert_close(got.float(), expected.float(), atol=0.045, rtol=0.02)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires flash attention")
def test_left_window_edge_and_first_position_of_next_doc():
    q = torch.zeros(1, 8, 2048, 64, device="cuda", dtype=torch.bfloat16)
    v = torch.zeros_like(q[:, :2])
    v[:, :, 0] = 1024
    v[:, :, 1799] = 1024
    cu = torch.tensor([0, 1800, 2048, 2048], device="cuda", dtype=torch.int32)
    out = Segments(cu, 1023).attend_documents(q, torch.zeros_like(v), v)
    assert torch.all(out[:, :, 1023] == 1)
    assert torch.all(out[:, :, 1024] == 0)
    assert torch.all(out[:, :, 1800:] == 0)
