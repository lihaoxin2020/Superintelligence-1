import pytest
import torch

from climb.rematerialize import budget, with_budget


@pytest.mark.parametrize("value", [-1, "nan", float("inf"), 1.001])
def test_reject_invalid(value):
    with pytest.raises(ValueError):
        budget(value)


def test_default_keeps_the_compiled_function():
    assert with_budget(sum, None) is sum


@pytest.mark.parametrize("fraction", [0.0, 0.55, 1.0])
def test_budget_backward(fraction):
    def f(inputs, labels, blocks):
        return ((inputs.cos() @ labels).sin() * blocks).sum()

    x = torch.randn(6, 8, requires_grad=True)
    w = torch.randn(8, 7, requires_grad=True)
    b = torch.randn(6, 7)
    expected = f(x, w, b)
    actual = torch.compile(with_budget(f, fraction), backend="aot_eager", fullgraph=True, dynamic=False)(
        x, w, b
    )
    torch.testing.assert_close(actual, expected)
    for a, b in zip(
        torch.autograd.grad(actual, (x, w)), torch.autograd.grad(expected, (x, w)), strict=True
    ):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("compiled", [True, False])
def test_mlp_equivalence(packed, compiled):
    import copy
    from types import SimpleNamespace

    from climb.rematerialize import checkpoint_feed_forward
    from model import MLP

    torch.manual_seed(33)
    ref = MLP(SimpleNamespace(d_model=32, d_ff=64))
    ref.pack_projections = packed
    candidate = checkpoint_feed_forward(copy.deepcopy(ref))
    with pytest.raises(ValueError, match="fresh"):
        checkpoint_feed_forward(candidate)
    assert ref.state_dict().keys() == candidate.state_dict().keys()
    candidate.load_state_dict(ref.state_dict(), strict=True)
    run = (
        torch.compile(candidate, backend="aot_eager", dynamic=False, fullgraph=True)
        if compiled
        else candidate
    )
    x = torch.randn(3, 5, 32, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    a, b = ref(x), run(y)
    torch.testing.assert_close(a, b)
    a.square().mean().backward()
    b.square().mean().backward()
    for src, dst in zip([x, *ref.parameters()], [y, *candidate.parameters()], strict=True):
        torch.testing.assert_close(src.grad, dst.grad)
