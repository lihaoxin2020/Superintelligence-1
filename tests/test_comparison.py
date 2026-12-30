import numpy as np
import pytest

from climb.paired import average, paired_accuracy, paired_nll
from climb.sampling import draws, expected_share


def test_paired_binary_results_and_identity():
    rng = np.random.default_rng(45)
    a = [1, 0, 0, 1, 1, 0]
    r, dist = paired_accuracy(a, a, rng, 1000)
    assert r["delta"] == r["low"] == r["high"] == 0
    assert not dist.any()
    r, dist = paired_accuracy(a, [0, 1, 1, 1, 1, 0], rng, 5000)
    assert r["delta"] == pytest.approx(1 / 6) and r["wins"] == 2 and r["losses"] == 1
    assert r["low"] < 0 < r["high"]
    assert dist.mean() == pytest.approx(1 / 6, abs=0.025)


def test_paired_nll_uses_label_weights():
    rng = np.random.default_rng(11)
    a = [[3.0, 1], [16.0, 8]]
    b = [[2.0, 1], [8.0, 8]]
    r, dist = paired_nll(a, b, rng, 1000)
    assert r["reference"] == pytest.approx(19 / 9)
    assert r["delta"] == pytest.approx(-1.0) and (dist == -1.0).all()
    same, ds = paired_nll(a, a, rng, 1000)
    agg = average({"a": r, "b": same}, {"a": dist, "b": ds}, ["a", "b"])
    assert agg["delta"] == pytest.approx(-0.5)
    with pytest.raises(ValueError):
        paired_nll(a, [[3.0, 2], [16.0, 8]], rng, 1000)


def test_expected_share_and_whole_document_simulator():
    parts = [dict(tokens=1000, weights=dict(a=1, b=1), realized=dict(a=250, b=750))]
    names = ["a", "b"]
    target, expected, observed = expected_share(parts, names, np.array([2.0, 6.0]))
    assert target.tolist() == [0.5, 0.5]
    assert expected.tolist() == observed.tolist() == [0.25, 0.75]
    rng = np.random.default_rng(30)
    samples = [draws(rng, parts, names, [np.full(1000, 2), np.full(1000, 6)]) for _ in range(80)]
    assert np.allclose(np.mean(samples, axis=0), expected, atol=0.02)
    assert draws(rng, parts, names, [np.array([1]), np.array([1])]) is None


def test_phase_score_is_frozen_before_both_unseen_regions():
    from climb.shift import sample_offsets, summarize

    before, after = sample_offsets(350_000_000, 327_680_000, 500_000_000)
    assert len(before) == len(after) == 64
    assert before.min() >= 327_680_000
    assert before.max() + 8 * 2048 < 350_000_000 <= after.min()
    assert after.max() + 8 * 2048 <= 500_000_000
    assert (np.diff(before) >= 8 * 2048).all()
    assert (np.diff(after) >= 8 * 2048).all()
    with pytest.raises(ValueError):
        sample_offsets(350_000_000, 349_800_000, 500_000_000)
    result = summarize([np.array([[12.0, 4], [9.0, 3]]), np.array([[8.0, 4], [6.0, 3]])])
    assert result["shift/delta"] == result["shift/lower"] == result["shift/upper"] == -1
