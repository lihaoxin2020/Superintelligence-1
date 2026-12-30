from copy import deepcopy

import pytest

from climb.choices import SCIENCE, HEADLINE
from climb.confirm_rates import choices, CONTRASTS
from climb.rates import study
from climb.runtime import DEV


def cell(values):
    return {t: [dict(id=i, gold=1, **{HEADLINE[t]: v}) for i, v in enumerate(values)] for t in SCIENCE}


def test_difference_of_differences_on_the_same_questions():
    rows = [cell(v) for v in ([0, 1, 0, 1], [1, 1, 1, 0], [1, 0, 0, 1], [1, 1, 1, 1])]
    out = choices(rows, reps=100)
    for k, target in zip(CONTRASTS, [0.25, 0.5, 0, 0.25, 0.25], strict=True):
        for field in ["science", *SCIENCE]:
            assert out[k][field]["delta"] == pytest.approx(target)
    bad = deepcopy(rows)
    bad[2][SCIENCE[0]][1]["gold"] = 0
    with pytest.raises(ValueError, match="unaligned"):
        choices(bad)
    with pytest.raises(ValueError):
        choices(rows[:3])


def test_paired_items_cancel_and_labels_can_have_different_weights():
    baseline, better = cell([0, 1, 0, 1]), cell([1, 0, 1, 1])
    result = choices([baseline, better, baseline, better], reps=40)
    assert result["interaction"]["science"] == dict(delta=0.0, low=0.0, high=0.0)
    scores = [{k: [[n, 1], [n, 3]] for k in DEV} for n in (8, 6, 7, 4)]
    out = study(scores, effects=CONTRASTS, reps=40)
    assert out["ordinary_rate"]["mean"]["delta"] == -1
    assert out["five_block_rate"]["mean"]["delta"] == -1.5
    assert out["interaction"]["mean"]["delta"] == -0.5
