import numpy as np
import pytest

from climb.clip_warning import BATCH, EOS, describe, receipt, summarize


def test_fragment_uses_end_markers_and_preserves_carry_in_and_out():
    def make(ends):
        x = np.arange(100, dtype="<u2")
        x[ends] = EOS
        return describe(x)

    assert make([49, 60, 80])["document"]
    assert make([10, 49])["longest"] == 50
    assert not make([48, 85])["document"]
    assert make([0, 1, 2])["longest"] == 97
    assert make([])["longest"] == 100
    assert make([20, 99])["longest"] == 79
    with pytest.raises(ValueError):
        describe(np.array([EOS] * 12, dtype="<u2"))


def test_frequency_excludes_boundaries_in_both_counts():
    a = np.arange(100, dtype="<u2")
    a[::10] = EOS
    a[1:9] = 201
    assert not describe(a)["token"]
    a[9] = 201
    assert describe(a) == dict(labels=90, longest=10, commonest=9, document=False, token=True)


def test_warning_union_preserves_overlap_and_strict_gradient_threshold():
    data = [
        dict(step=i, labels=17, document=d, token=t)
        for i, (d, t) in enumerate(
            [(True, False), (False, True), (True, True), (False, False), (False, False)], 5001
        )
    ]
    rows = [
        {"progress/step": i, "progress/tokens": i * BATCH, "train/labels": 17, "optim/grad_norm": n}
        for i, n in enumerate([1.01, 1, 8, 0.01, 1.1], 5001)
    ]
    union, doc, token, both = summarize(data, rows)
    assert (union["flagged"], union["hits"], union["false_alarms"], union["misses"]) == (3, 2, 1, 1)
    assert union["precision"] == union["recall"] == 2 / 3 and union["unflagged_rate"] == 0.5
    assert doc["hits"] == 2 and token["hits"] == 1 and both["hits"] == 1
    assert receipt(data, "x")["predictions"] != receipt(data[::-1], "x")["predictions"]
    rows[-1]["train/labels"] = 16
    with pytest.raises(ValueError, match="label"):
        summarize(data, rows)


def test_no_events():
    step = 5001
    data = [dict(step=step, labels=10, document=False, token=False)]
    rows = [
        {"progress/step": step, "progress/tokens": step * BATCH, "train/labels": 10, "optim/grad_norm": 1.0}
    ]
    assert all(
        r["precision"] is None and r["recall"] is None and r["unflagged_rate"] == 0
        for r in summarize(data, rows)
    )
