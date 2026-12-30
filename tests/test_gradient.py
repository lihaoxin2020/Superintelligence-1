import pytest
import torch

from climb.gradient import alignment, groups, numbers, plan


def test_assign_each_shifted_target_to_one_document():
    y = torch.tensor([[[4, 5, 32000, -100, 9, 32000, -100, 11]]])
    full, a, b = groups(y, 10, 14, 17)
    assert torch.equal(full, y)
    assert a.flatten().tolist() == [-100, -100, -100, -100, 9, 32000, -100, -100]
    assert b.flatten().tolist() == [4, 5, 32000, -100, -100, -100, -100, 11]
    assert torch.equal((a != -100).int() + (b != -100).int(), (y != -100).int())
    # The last label is the lookahead outside the last input.
    assert groups(y, 10, 17, 27)[1][0, 0, -1] == 11


def test_linearity_and_normalizations():
    a = torch.tensor([3.0, 0])
    b = torch.tensor([0.0, 4])
    v = numbers([10, 2, 8], [0.7, 0.3, 0.4], [a + b, a, b], {"optim/grad_norm": 13.0, "train/loss": 1.0})
    assert v["residual"] == 0 and v["cosine"] == 0 and v["norm"] == 5
    assert v["projection"] == pytest.approx(0.36)
    assert (v["main_mean_norm"], v["remaining_mean_norm"]) == (15.0, 5.0)
    assert v["main_mean_loss"] == pytest.approx(1.5)
    assert v["remaining_mean_loss"] == 0.5
    assert v["training_norm"] == 13.0
    with pytest.raises(ValueError, match="loss"):
        numbers([10, 2, 8], [0.6, 0.3, 0.4], [a + b, a, b], {})
    with pytest.raises(ValueError, match="degenerate"):
        alignment(a, a, torch.zeros_like(b))


def test_projection_can_exceed_one_with_opposed_gradients():
    a = torch.tensor([3.0, 0])
    b = torch.tensor([-2.0, 0])
    out = alignment(a + b, a, b)
    assert out["projection"] == 3 and out["cosine"] == -1 and out["residual"] == 0


def test_preceding_weights_and_common_control():
    assert plan("g09") == [(820, 821), (1205, 1206)]
    assert plan("g08") == [(750, i) for i in (726, 821, 995, 1206, 1542)]


def test_long_spread_out_gradients_match_exact_norm_and_cauchy_bound():
    count = 2**22
    a = torch.full((count + 2,), 2.0**-14, dtype=torch.float32)
    a[0] = 1
    a[-1] = 0
    b = torch.zeros_like(a)
    b[-1] = 0.125
    row = alignment(a + b, a, b)
    a2 = 1 + count * 2.0**-28
    full2 = a2 + 0.125**2
    assert row["main"] ** 2 == pytest.approx(a2, abs=1e-11)
    assert row["norm"] ** 2 == pytest.approx(full2, abs=1e-11)
    assert row["projection"] == pytest.approx(a2 / full2, abs=1e-11)
    assert row["cosine"] == row["residual"] == 0
    assert abs(row["projection"]) <= row["main"] / row["norm"] + 1e-11
