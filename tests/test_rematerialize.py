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
