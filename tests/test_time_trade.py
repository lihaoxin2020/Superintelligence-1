"""Pretraining and arithmetic use different token and time budgets."""

import pytest

from climb.time_trade import comparisons, cost


def test_estimates_use_a_common_order_and_fixed_questions():
    base = [[0, 0, 1, 0], [1, 1, 1, 0], [0, 1, 1, 0], [1, 1, 1, 1]]
    rows = [[{"id": i, "correct": v} for i, v in enumerate(a)] for a in base]
    out = comparisons(rows)
    assert [
        out[k]["delta"]
        for k in ("practice_k", "practice_h", "pretrain_short", "pretrain_long", "trade", "interaction")
    ] == [0.5, 0.5, 0.25, 0.25, 0.25, 0]
    other = comparisons(rows, {1})
    assert other["interaction"]["delta"] == pytest.approx(1 / 3)
    assert other["trade"]["n"] == 3
    assert other["trade"]["delta"] == pytest.approx(1 / 3)
    assert comparisons([rows[0]] * 4)["interaction"]["low"] == 0
    with pytest.raises(ValueError):
        comparisons([rows[0], rows[1], rows[2], rows[3][::-1]])


def test_cost_matches_the_verified_parent():
    job = dict(
        name="k", checkpoint="one", method="pretrain", status="matched", active_s=100, tokens=500_000_000
    )
    lesson = dict(parent="k", source_sha256="one", seconds=11, inputs=90, labels=45)
    row = cost(job, lesson)
    assert row["active_s"] == 111 and row["pretrain"] == 500_000_000 and row["inputs"] == 90
    for field, val in [("checkpoint", "two"), ("method", "math"), ("name", "c"), ("status", "ongoing")]:
        with pytest.raises(ValueError):
            cost(dict(job, **{field: val}), lesson)


def test_report_cross_checks_the_four_parents_and_effects(tmp_path, monkeypatch):
    from climb import report
    from climb.fetch import digest
    from climb.runtime import write_json
    from climb.time_trade import CONTRASTS, NAMES, SUITES

    monkeypatch.setattr(report, "ROOT", tmp_path)
    assert report.time_trade_records() == ([], [])
    audit = tmp_path / "audit"
    audit.mkdir()
    screen = audit / "near-math.json"
    write_json(screen, {"test": "comparison"})
    cells = []
    for i, name in enumerate(NAMES):
        parent = "k" if i < 2 else "h"
        for key, data in [
            (name, dict(checkpoint_sha256=name, source={"sha256": parent})),
            (parent, dict(checkpoint_sha256=parent)),
        ]:
            folder = tmp_path / "runs" / key
            folder.mkdir(parents=True, exist_ok=True)
            write_json(folder / "complete.json", data)
        cells.append(dict(name=name, parent=parent, sha256=name, source_sha256=parent))
    contrasts = [
        dict(task=t, filtered=f, comparison=c)
        for _, t, _ in SUITES
        for f in (True, False)
        for c in CONTRASTS
    ]
    path = audit / "time_trade.json"
    data = dict(models=cells, contrasts=contrasts, seed=1, reps=10, screen=digest(screen))
    write_json(path, data)
    models, estimates = report.time_trade_records()
    assert len(models) == 4 and len(estimates) == 24
    write_json(path, dict(data, contrasts=contrasts[:-1]))
    with pytest.raises(ValueError, match="incomplete"):
        report.time_trade_records()
    cells[2]["source_sha256"] = "k"
    write_json(path, data)
    with pytest.raises(ValueError, match="weights"):
        report.time_trade_records()
