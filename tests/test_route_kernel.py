import os

import pytest
import torch

from climb.route_kernel import Route, TrainingRoute, enable
from climb.runtime import experiment_config
from model import BlockAttnRes, Model

INTERPRETER = os.environ.get("TRITON_INTERPRET") == "1"
GPU = torch.cuda.is_available() and not INTERPRETER


def test_opt_in_preserves_weights_and_keys():
    cfg = experiment_config(n_layers=2, n_heads=8, vocab_size=96, attn_res_blocks=2)
    model = Model(cfg).eval()
    ids = torch.arange(8).reshape(1, -1)
    with torch.no_grad():
        expected = model(ids)
    keys = list(model.state_dict().keys())
    before = [id(t) for t in model.parameters()]
    assert enable(model) is model
    assert list(model.state_dict().keys()) == keys
    assert before == [id(t) for t in model.parameters()]
    assert isinstance(model.final_attn_res, TrainingRoute)
    with torch.no_grad():
        torch.testing.assert_close(expected, model(ids), atol=0, rtol=0)


def test_guard_shapes_before_launch():
    q = torch.ones(512)
    with pytest.raises(ValueError, match="unsupported routing shape"):
        Route.apply(q, q, 1e-6, False, torch.randn(1, 2, 512))
    with pytest.raises(ValueError, match="contiguous"):
        Route.apply(q, q, 1e-6, False, torch.randn(1, 2, 512), torch.randn(2, 2, 512))


def relative(x, y):
    return (x.float() - y.float()).norm().item() / max(x.float().norm().item(), 1e-8)


def compare(device, count, bf, compiled=False, zero=False):
    layer = BlockAttnRes(512).to(device).train()
    with torch.no_grad():
        if not zero:
            layer.query.normal_(0, 0.045)
        layer.key_norm.weight.uniform_(0.7, 1.3)
    shape = (2, 67, 512) if device == "cuda" else (1, 4, 512)
    sources = [
        torch.randn(
            shape, dtype=torch.bfloat16 if bf and i else torch.float32, device=device, requires_grad=True
        )
        for i in range(count)
    ]
    inp = [layer.query, layer.key_norm.weight, *sources]
    grad = torch.randn_like(sources[0])
    fn = TrainingRoute(layer) if device == "cuda" else None
    if compiled:
        fn = torch.compile(fn, fullgraph=True, dynamic=False)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf):
        ref = layer(sources[:-1], sources[-1])
        if device == "cpu":
            out = Route.apply(layer.query, layer.key_norm.weight, 1e-6, False, *sources)
        else:
            out = fn(sources[:-1], sources[-1])
    actual = torch.autograd.grad(out, inp, grad)
    expected = torch.autograd.grad(ref, inp, grad)
    error = relative(ref.detach(), out.detach())
    grad_errors = [relative(x, y) for x, y in zip(expected, actual, strict=True)]
    print(
        "sources",
        count,
        "bf16",
        bf,
        "compile",
        compiled,
        "zero",
        zero,
        "relative",
        error,
        "grads",
        grad_errors,
    )
    assert error < (0.015 if bf else 3e-5)
    assert all(torch.isfinite(g).all() for g in actual)
    assert max(grad_errors) < (0.025 if bf else 4e-5)


@pytest.mark.skipif(not (INTERPRETER or GPU), reason="use a GPU or the Triton CPU interpreter")
def test_float_forward_and_vjp():
    torch.manual_seed(32)
    old = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        for count in range(2, 7):
            compare("cuda" if GPU else "cpu", count, False)
    finally:
        torch.set_float32_matmul_precision(old)


@pytest.mark.skipif(not GPU, reason="BF16 rounding and compilation require the GPU")
def test_bf16_eager_and_compiled_gradients():
    torch.manual_seed(321)
    for count in range(2, 7):
        compare("cuda", count, True)
    # Exercise the padded pointer list and the full list under Inductor.
    compare("cuda", 2, True, compiled=True)
    compare("cuda", 6, True, compiled=True)
    compare("cuda", 3, True, zero=True)
