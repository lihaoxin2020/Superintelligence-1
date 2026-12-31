from xml.etree import ElementTree as ET

import pytest

from climb.figures import continuation_chart
from climb.report import training_intervals


def row(step, labels, loss, val=None):
    record = {
        "progress/step": step,
        "progress/tokens": step * 10,
        "train/labels": labels,
        "runtime/micro": 16,
        "runtime/accumulation": 4,
        "optim/lr": 0.001,
        "optim/muon_lr": 0.002,
        "train/loss": loss,
    }
    if val is not None:
        record["val/mean_loss"] = val
    return record


def test_weighted_intervals_and_chart(tmp_path):
    a = [row(1, 9, 2), row(2, 1, 3, 2.8), row(3, 4, 3.1, 2.7)]
    b = [row(1, 9, 2.2), row(2, 1, 3, 2.79), row(3, 4, 3.05, 2.71)]
    rows = training_intervals(a, b)
    assert [(r["start"], r["tokens"], r["labels"]) for r in rows] == [(0, 20, 10), (20, 30, 4)]
    assert rows[0]["train_gap"] == pytest.approx(0.18)
    assert rows[0]["val_gap"] == pytest.approx(-0.01)
    assert rows[1]["train_gap"] == pytest.approx(-0.05)
    assert rows[1]["val_gap"] == pytest.approx(0.01)
    continuation_chart({}, tmp_path)
    assert not (tmp_path / "continuation.svg").exists()
    continuation_chart(dict(continuation_loss=rows), tmp_path)
    svg = ET.parse(tmp_path / "continuation.svg")
    assert len(svg.findall(".//{*}circle")) == 4


@pytest.mark.parametrize(
    "key",
    ["progress/step", "progress/tokens", "train/labels", "runtime/micro", "optim/lr", "optim/muon_lr"],
)
def test_refuse_mismatched_conditions(key):
    a = row(1, 9, 2, 2)
    with pytest.raises(ValueError):
        training_intervals([a], [{**a, key: a[key] + 1}])


def test_refuse_missing_intervals():
    a = row(1, 9, 2, 2)
    b = row(1, 9, 2)
    for pair in (([a], []), ([a], [b]), ([b], [b]), ([row(1, 11, 2, 2)], [row(1, 11, 2, 2)])):
        with pytest.raises(ValueError):
            training_intervals(*pair)
