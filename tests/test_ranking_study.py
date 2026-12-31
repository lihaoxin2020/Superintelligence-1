import pytest

from climb.ranking_study import SCHEDULE, compare, matrix, check_schedule


def answers(raw, norm):
    return [
        dict(id=i, gold=i % 2, acc=a, acc_norm=b) for i, (a, b) in enumerate(zip(raw, norm, strict=True))
    ]


def test_comparison_keeps_normalization_and_task_weighting():
    easy = [answers([0, 0], [1, 1]), answers([1, 0], [1, 1])] * 2
    hard = [answers([0], [0]), answers([0], [1])] * 2
    support = [answers([0] * 6, [0] * 6)] * 2 + [answers([1] * 6, [0] * 6)] * 2
    rates, deltas = compare(dict(arc_easy=easy, arc_challenge=hard, sciq=support), 200)
    assert rates["arc"] == [0, 0.75, 0, 0.75]
    assert rates["science"] == pytest.approx([0, 0.5, 1 / 3, 5 / 6])
    shifts = [r for r in deltas if r["task"] == "science"]
    assert [r["delta"] for r in shifts] == pytest.approx([0.5, 0.5, 1 / 3, 1 / 3])
    assert shifts[0]["low"] == pytest.approx(shifts[1]["low"], abs=1e-14)
    assert shifts[0]["high"] == pytest.approx(shifts[1]["high"], abs=1e-14)


def test_science_rejects_item_and_label_changes():
    rows = [answers([1, 0], [0, 1]) for _ in range(4)]
    rows[2][1]["id"] = 0
    with pytest.raises(ValueError, match="unmatched"):
        matrix("sciq", rows)
    rows[2][1]["id"] = 1
    rows[2][1]["gold"] = 2
    with pytest.raises(ValueError, match="unmatched"):
        matrix("sciq", rows)
    with pytest.raises(ValueError, match="equal groups"):
        matrix("sciq", rows[:3])


def test_check_distinguishes_the_ranking_loss_from_answer_loss():
    metrics = {k: i for i, k in enumerate(SCHEDULE)}
    row = {**metrics, "train/rank_loss": 0.5, "train/answer_nll": 1.25, "train/task_loss": 1}
    paired = {**row, "train/task_loss": 0.5}
    assert check_schedule([row], 0.4) == check_schedule([paired], 0)
    assert check_schedule([row], 0.4) != check_schedule([{**paired, "optim/lr": 1e-4}], 0)
    with pytest.raises(ValueError, match="task loss"):
        check_schedule([row], 0)
