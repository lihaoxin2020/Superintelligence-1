"""Compare an unfused cap + CE with the optional row kernels including their VJP."""

import pytest
import torch
import torch.nn.functional as F

from climb.capped_loss import INTERPRET, capped_loss

CUDA = torch.cuda.is_available() and not INTERPRET


def test_loss_guards():
    x, y = torch.ones(4, 7), torch.zeros(4, dtype=torch.long)
    with pytest.raises(ValueError, match="one label"):
        capped_loss(x, y[:-1], 30)
    with pytest.raises(ValueError, match="rounding"):
        capped_loss(x, y, 30)
    with pytest.raises(ValueError, match="cap"):
        capped_loss(x, y, 0, round_cap=False)
    with pytest.raises(ValueError, match="32768"):
        capped_loss(torch.zeros(4, 32769), y, 30)
    with pytest.raises(ValueError, match="contiguous"):
        capped_loss(x.t(), y, 30)
    with pytest.raises(ValueError, match="long"):
        capped_loss(x, y.float(), 30)


def compare(device, v, bf, rounded, predict, compiled=False):
    torch.manual_seed(528)
    cap = 30.0
    n = 7 if device == "cpu" else 257
    x = torch.randn(n, v, device=device) * 3.7
    x[0].zero_()
    x[1, -1] = 123.0
    x[2, 0] = -150.0
    x[3, 5:7] = 70.0
    x[4].mul_(8)
    if bf:
        x = x.bfloat16()
    x.requires_grad_()
    y = torch.randint(v, (n,), device=device)
    y[:5] = torch.tensor([2, v - 1, 0, 6, -100], device=device)
    y[5::11] = -100
    expected = cap * torch.tanh(x.float() / cap)
    if rounded:
        expected = expected.bfloat16().float()
    ref = F.cross_entropy(expected, y, reduction="none")

    def call(a, b):
        return capped_loss(a, b, cap, round_cap=rounded, predict=predict)

    if compiled:
        call = torch.compile(call, dynamic=False, fullgraph=True)
    out, pred = call(x, y)
    grad = torch.randn(n, device=device) * 0.0021
    dx = torch.autograd.grad(out, x, grad)[0]
    dx0 = torch.autograd.grad(ref, x, grad)[0]
    max_loss_gap = (ref.detach() - out.detach()).abs().max().item()
    relative = (dx.float() - dx0.float()).norm().item() / dx0.float().norm().item()
    print(
        device, v, bf, rounded, predict, compiled, "loss gap", max_loss_gap, "relative grad gap", relative
    )
    assert (out[y == -100] == 0).all() and (dx[y == -100] == 0).all()
    torch.testing.assert_close(ref, out, rtol=1e-5, atol=1e-5)
    assert relative < (0.0015 if bf else 3e-6)
    if predict:
        assert torch.equal(pred, expected.argmax(-1))
    else:
        assert pred.numel() == 0


@pytest.mark.skipif(not INTERPRET, reason="use TRITON_INTERPRET=1")
@pytest.mark.parametrize("v", [37, 32064])
def test_interpreter_loss(v):
    compare("cpu", v, False, False, True)


@pytest.mark.skipif(not (INTERPRET or CUDA), reason="needs Triton")
def test_bad_class_is_nonfinite():
    device = "cpu" if INTERPRET else "cuda"
    y = torch.tensor([-100, -1, 100, 0, 7], device=device)
    x = torch.zeros(5, 8, device=device)
    loss, _ = capped_loss(x, y, 10.0, round_cap=False)
    assert torch.isnan(loss).tolist() == [False, True, True, False, False]
    assert loss[0] == 0


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize(
    "v,bf,rounded,predict,compiled",
    [
        (111, False, False, True, False),
        (32064, True, True, True, False),
        (32064, True, False, False, False),
        (32064, True, False, False, True),
    ],
)
def test_cuda_loss(v, bf, rounded, predict, compiled):
    compare("cuda", v, bf, rounded, predict, compiled)


def small_model(device):
    from climb.runtime import experiment_config
    from model import Model

    torch.manual_seed(720)
    cfg = experiment_config(vocab_size=128, d_model=64, d_ff=128, n_heads=4, n_kv_heads=2, n_layers=2)
    return Model(cfg).to(device)


def test_raw_head_is_opt_in():
    model = small_model("cpu")
    ids = torch.arange(27).view(3, 9)
    raw = model(ids, raw_logits=True)
    ordinary = model(ids)
    cap = model.cfg.logit_softcap
    torch.testing.assert_close(ordinary, torch.tanh(raw / cap) * cap, rtol=0, atol=0)
    assert not torch.equal(raw, ordinary)
    assert model.lm_head.weight is model.tok_emb.weight


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_selected_math_and_preference_logits():
    import numpy as np

    from climb.adapt_data import math_loss, pack_sft
    from climb.preferences import sequence_scores

    model = small_model("cuda")
    examples = [
        (np.array([12, 18, 4, 2, 6, 55]), 2),
        (np.array([3, 19, 21, 28, 44, 55, 77]), 4),
    ]
    packed, _ = pack_sft(examples, "cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ref, stats, n, k = math_loss(model, examples)
        fused, metrics, count, targets = math_loss(model, examples, loss_kernel=True)
        original = sequence_scores(model, packed)
        result = sequence_scores(model, packed, loss_kernel=True)
    torch.testing.assert_close(fused, ref)
    torch.testing.assert_close(metrics, stats)
    torch.testing.assert_close(result, original)
    assert (n, k) == (count, targets) == (11, 7)
    w = model.tok_emb.weight
    for a, b in ((ref, fused), (original.diff().sum(), result.diff().sum())):
        gradient = torch.autograd.grad(a, w)[0]
        observed = torch.autograd.grad(b, w)[0]
        assert (observed - gradient).norm() / gradient.norm() < 0.003
