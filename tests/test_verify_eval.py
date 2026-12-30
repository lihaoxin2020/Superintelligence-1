import pytest

from climb.choices import Item
from climb.math_eval import answer_record
from climb.verify_eval import inspect_metrics, score_choices, score_generated


def test_rescore_rankings_and_gold():
    items = [Item(["q", "q"], ["short", "long answer"], 1)]
    record = dict(id=0, gold=1, raw=0, norm=1, acc=0, acc_norm=1, scores=[-1, -1.5])
    score_choices(items, [record])
    for k, value in [("acc", 1), ("norm", 0), ("gold", 0), ("scores", [-1, float("inf")])]:
        with pytest.raises(ValueError):
            score_choices(items, [{**record, k: value}])


def test_generated_output_order_and_reference_are_checked():
    items = [("a", "4"), ("b", "2")]
    completions = [r"\boxed{4}", "No answer"]
    rows = [answer_record(i, text, items[i][1], 60, 512) for i, text in enumerate(completions)]
    outputs = [dict(id=i, completion=text) for i, text in enumerate(completions)][::-1]
    summary = score_generated(items, rows, outputs, 512)
    assert summary["pass1"] == 0.5 and summary["invalid"] == 1
    with pytest.raises(ValueError, match="repeated"):
        score_generated(items, rows, [outputs[0]] * 2, 512)
    with pytest.raises(ValueError, match="mismatch"):
        score_generated(items, [{**rows[0], "correct": 0}, rows[1]], outputs, 512)
    with pytest.raises(ValueError, match="mismatch"):
        score_generated(items[::-1], rows, outputs, 512)


def test_logged_metrics_match_at_full_precision():
    inspect_metrics({"task/acc": 0.300000009}, {"acc": 0.3}, "task/")
    for values in [{}, {"acc": 0.301}, {"acc": float("nan")}]:
        with pytest.raises(ValueError):
            inspect_metrics(values, {"acc": 0.3})
