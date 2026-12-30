"""Science checkpoints, decision thresholds and the separate post-H01 branches."""

import pytest
import numpy as np

from climb.trajectory import classify, transition, decide, select, TIMELINE, CHILDREN, BASE
from climb.runtime import DEV
from climb.choices import SCIENCE, HEADLINE
from climb.paired import paired_accuracy, average


def test_counts_are_disjoint_and_exhaustive():
    results = np.asarray(
        [
            [1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 1, 1],
            [1, 0, 0, 0, 0],
            [1, 0, 1, 0, 1],
            [0, 0, 1, 0, 0],
            [0, 1, 0, 1, 1],
        ]
    ).T
    assert classify(results) == dict(n=7, always=1, never=1, gained=1, lost=1, changed_twice_or_more=3)
    with pytest.raises(ValueError, match="five"):
        classify(results[:4])
    results[0, 1] = 2
    with pytest.raises(ValueError, match="binary"):
        classify(results)


def test_science_changes_keep_equal_weight_for_uneven_task_sizes():
    a = [[0, 0], [1, 1, 1, 1], [0, 1, 0, 0, 1]]
    b = [[1, 1], [1, 0, 1, 0], [0, 1, 0, 0, 1]]
    values, draws = {}, {}
    rng = np.random.default_rng(417)
    for k, x, y in zip(SCIENCE, a, b, strict=True):
        tag = k + "/" + HEADLINE[k]
        values[tag], draws[tag] = paired_accuracy(x, y, rng, 2000)
    values["science"] = average(values, draws, list(draws))
    data = transition("first", "second", values)
    assert data["gain"] == data["loss"] == 2 and data["n"] == 11
    assert data["delta"] == pytest.approx((1 - 0.5) / 3)
    assert data["low"] < data["delta"] < data["high"]
    values["science"]["delta"] = 0
    with pytest.raises(ValueError, match="headline"):
        transition("x", "y", values)


def scores(name, delta, correct_delta=-0.01):
    return dict(
        name=name,
        science=0.5 + correct_delta,
        mean=3 + sum(delta) / 4,
        **{task: 3 + change for task, change in zip(DEV, delta, strict=True)},
    )


def test_eligibility_uses_absolute_cutoffs_and_both_branches():
    baseline = scores(BASE, [0] * 4, 0)
    equal = scores(CHILDREN[0], [-0.01] * 4)
    chosen = scores(CHILDREN[1], [-0.02, -0.02, -0.02, 0])
    assert decide(baseline, equal)["eligible"]
    assert not decide(baseline, scores("bad", [-0.01] * 4, -0.0101))["eligible"]
    assert not decide(baseline, scores("bad", [-0.05, -0.04, 0, 0]))["eligible"]
    assert not decide(baseline, scores("bad", [-0.009] * 4))["eligible"]
    assert select(baseline, [equal, chosen])["winner"] == CHILDREN[1]
    assert select(baseline, [scores(k, [0] * 4) for k in CHILDREN])["winner"] is None
    with pytest.raises(ValueError, match="branches"):
        select(baseline, [equal])
    assert TIMELINE[-1] == BASE and len(TIMELINE) == 5
