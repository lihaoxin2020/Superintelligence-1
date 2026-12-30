import copy

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from climb.replay import ROWS, TARGETS, WIDTH, parent_kl, sample
from climb.runtime import EOS, experiment_config
from model import Model


def test_deterministic_replay_avoids_invalid_predictions():
    source = np.arange(WIDTH * 16, dtype=np.uint16)
    source[::10] = EOS
    first = sample(source, 1234, 9)
    for a, b in zip(first, sample(source, 1234, 9), strict=True):
        np.testing.assert_array_equal(a, b)
    ids, rows, cols = first
    assert ids.shape == (ROWS, WIDTH)
    assert len(set(zip(rows, cols, strict=True))) == TARGETS
    assert (ids[rows, cols] != EOS).all()
    assert not np.array_equal(ids, sample(source, 1234, 10)[0])
    with pytest.raises(ValueError, match="EOS"):
        sample(np.full_like(source, EOS), 1, 2)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is optional")
        ),
    ],
)
def test_kl_direction_and_boundaries(device):
    torch.manual_seed(7)
    cfg = experiment_config(d_model=32, n_heads=4, n_kv_heads=2, n_layers=2, d_ff=64)
    m = Model(cfg).to(device)
    p = copy.deepcopy(m).eval()
    ids = torch.tensor([[5, 7, EOS, 11, 2, 9]], device=device)
    rows = torch.tensor([0, 0], device=device)
    cols = torch.tensor([3, 4], device=device)
    batch = (ids, rows, cols)
    assert abs(parent_kl(m, p, batch).item()) < 1e-6
    with torch.no_grad():
        m.tok_emb.weight[11, 0] += 1
        s = m(ids, eos_token_id=EOS)[rows, cols].log_softmax(-1)
        t = p(ids, eos_token_id=EOS)[rows, cols].softmax(-1)
        expected = F.kl_div(s, t, reduction="batchmean")
    value = parent_kl(m, p, batch)
    torch.testing.assert_close(value, expected, atol=2e-6, rtol=2e-5)
    assert value > 0
    changed = ids.clone()
    changed[0, :2] = 8
    torch.testing.assert_close(value, parent_kl(m, p, (changed, rows, cols)))
    value.backward()
    assert all(x.grad is None for x in p.parameters())
    assert m.tok_emb.weight.grad.abs().sum() > 0
    assert not m.lm_head._forward_pre_hooks and not p.lm_head._forward_pre_hooks
    if device == "cuda":
        m.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            kl = parent_kl(m, p, batch)
        kl.backward()
        assert torch.isfinite(m.tok_emb.weight.grad).all()
