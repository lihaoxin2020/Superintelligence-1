import pytest
import torch
import torch.nn.functional as F

from climb.kv_kernel import INTERPRET, Store, TrialDecoder, dequantize_reference, quantize_reference
from climb.runtime import experiment_config
from model import Model

CUDA = torch.cuda.is_available() and not INTERPRET


def test_scale_granularity_and_bytes():
    torch.manual_seed(2)
    x = torch.randn(2, 3, 17, 64).bfloat16()
    x[0, 1, 2] = 0
    x[0, 1, 3] *= 8192
    data, scales = quantize_reference(x)
    assert scales.shape == x.shape[:-1]
    assert torch.isfinite(scales).all() and (scales > 0).all()
    result = dequantize_reference(data, scales)
    assert torch.isfinite(result).all() and result[0, 1, 2].eq(0).all()
    assert (
        (result.float() - x.float()).norm(dim=-1) / x.float().norm(dim=-1).clamp_min(1e-10)
    ).max() < 0.04
    assert (data.nbytes + scales.nbytes) / x.nbytes == 66 / 128
    with pytest.raises(ValueError, match="64-wide"):
        Store((1, 1, 12, 32), "cpu")


@torch.inference_mode()
def agreement(device, fp8):
    torch.manual_seed(345)
    b, h, cap = 3, 2, 199
    store = Store((b, h, cap, 64), device, fp8=fp8)
    dtype = torch.float32 if INTERPRET else torch.bfloat16
    count = b * h * cap
    assert store.nbytes == count * 2 * (66 if fp8 else (256 if INTERPRET else 128))
    keys, vals = [
        torch.randn((b, cap, h, 64), device=device, dtype=dtype).transpose(1, 2) for _ in range(2)
    ]
    keys[1, 0, 34].zero_()
    vals[2, 1, -1].mul_(27.0)
    q = torch.randn((b, h, 4, 64), device=device, dtype=dtype)
    pos = torch.zeros(1, device=device, dtype=torch.long)
    # A prefill in two independent subbatches and a subsequent one-token write.
    store.append(keys[:2, :, :-1], vals[:2, :, :-1], pos)
    store.append(keys[2:, :, :-1], vals[2:, :, :-1], pos, 2)
    store.append(keys[:, :, -1:], vals[:, :, -1:], pos.fill_(cap - 1))
    if fp8:
        for target, buf, scale in zip((keys, vals), store.payload, store.scales, strict=True):
            ref, expected = quantize_reference(target)
            torch.testing.assert_close(scale, expected, rtol=0, atol=0)
            # A conversion can round in either direction at a quantizer midpoint.
            mismatch = (ref.float() != buf.float()).float().mean().item()
            assert mismatch < 0.001
        keys, vals = [dequantize_reference(x, s) for x, s in zip(store.payload, store.scales, strict=True)]
    else:
        assert torch.equal(keys, store.payload[0]) and torch.equal(vals, store.payload[1])
    for index, window in ((0, 0), (37, 12), (141, 0), (198, 1), (198, 108)):
        first = torch.tensor([[0], [min(index, 9)], [index]], device=device)
        positions = torch.arange(cap, device=device)[None, :]
        visible = (positions >= first) & (positions <= index)
        if window:
            visible &= positions > index - window
        ref = F.scaled_dot_product_attention(
            q.float(), keys.float(), vals.float(), attn_mask=visible[:, None, None, :]
        )
        got = store.attend(q, pos.fill_(index), first, window)
        error = ((ref - got.float()).norm() / ref.norm()).item()
        print("attention", device, "FP8", fp8, "index/window", index, window, "relative", error)
        assert error < (1e-5 if INTERPRET else 0.006)
    with pytest.raises(ValueError, match="queries"):
        store.attend(q[:, :, :3], pos, first, 0)
    with pytest.raises(ValueError, match="index"):
        store.attend(q, pos, first[:1], 0)
    with pytest.raises(ValueError, match="extent"):
        store.append(keys, vals, pos, 1)


@pytest.mark.skipif(not INTERPRET, reason="use TRITON_INTERPRET=1")
def test_kv_formula():
    agreement("cpu", False)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("fp8", [False, True])
def test_kv_cuda(fp8):
    agreement("cuda", fp8)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@torch.inference_mode()
@pytest.mark.parametrize("fp8", [False, True])
def test_graph_reuses_only_the_current_prompt(fp8):
    torch.manual_seed(3427)
    cfg = experiment_config(
        n_layers=3,
        n_heads=8,
        n_kv_heads=2,
        d_model=512,
        d_ff=384,
        max_seq_len=256,
        sliding_window=8,
        global_attention_every=2,
        vocab_size=128,
    )
    model = Model(cfg).eval().cuda().bfloat16()
    decoder = TrialDecoder(model, 4, 120, fp8=fp8, graph=True, stops=())
    eager = TrialDecoder(model, 4, 120, fp8=fp8, graph=False, stops=())
    for prompts in (
        [[2, 3, 4, 7], [21], [6, 7]],
        [[8, 2], [44, 1, 2, 3, 5, 6, 7, 8, 9, 88]],
        [list(range(72))],
    ):
        assert decoder.generate(prompts, 21) == eager.generate(prompts, 21)
    assert decoder.graph is not None
