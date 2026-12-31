import json

import pytest

from climb import report

from climb.arithmetic_retention import check_pair
from climb.lessons import FIELDS


def test_replay_preserves_every_task_step():
    cfg = dict(lr=0.0002, order_sha256="abc", initial=dict(sha256="model"), steps=2)
    replay = dict(cfg, retain_kl=0.5, reference="model", replay={}, replay_graph=True)
    first = [{k: i for k in FIELDS} for i in (1, 2)]
    second = [
        dict(r, **{"progress/replay_positions": i * 2048, "progress/replay_targets": i * 256})
        for i, r in enumerate(first, 1)
    ]
    check_pair(cfg, replay, first, second)
    for key, bad in (("initial", {}), ("order_sha256", "new"), ("retain_kl", 2), ("reference", "other")):
        with pytest.raises(ValueError):
            check_pair(cfg, dict(replay, **{key: bad}), first, second)
    for field in (*FIELDS, "progress/replay_positions", "progress/replay_targets"):
        with pytest.raises(ValueError):
            check_pair(cfg, replay, first, [dict(second[0], **{field: 0}), second[1]])
    with pytest.raises(ValueError, match="extra text"):
        check_pair(cfg, replay, second, second)


def test_retention_export_rechecks_comparability(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "ROOT", tmp_path)
    assert report.arithmetic_retention_records() == []
    a = dict(
        name="lesson",
        size="initial",
        kl=0.0,
        steps=1,
        order="ord",
        inputs=8,
        labels=2,
        examples=1,
        lr=0.0002,
        parent="H",
        source_sha256="parent",
        sha256="one",
    )
    b = dict(a, name="lesson-retain", kl=0.5, sha256="two")
    for row in (a, b):
        folder = tmp_path / "runs" / row["name"]
        folder.mkdir(parents=True)
        (folder / "complete.json").write_text(
            json.dumps(dict(checkpoint_sha256=row["sha256"], source=dict(sha256="parent")))
        )
    path = tmp_path / "audit" / "arithmetic_retention" / "initial.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps([a, b]))
    assert report.arithmetic_retention_records() == [a, b]
    for field, value in (
        ("size", "expanded"),
        ("sha256", "other"),
        ("order", "other"),
        ("labels", 3),
        ("kl", 2),
    ):
        path.write_text(json.dumps([a, dict(b, **{field: value})]))
        with pytest.raises(ValueError):
            report.arithmetic_retention_records()


def test_weaker_coefficients_do_not_change_replay():
    from climb.arithmetic_retention import check_replay

    cfg = dict(retain_kl=0.5, replay={"positions": 2048, "seed": 1337}, reference="hash", replay_graph=True)
    for k in 0.005, 0.05:
        reduced = dict(cfg, retain_kl=k)
        check_replay(cfg, reduced, k)
        for field, value in (
            ("replay_graph", False),
            ("replay", {}),
            ("reference", "other"),
            ("retain_kl", 0.1),
        ):
            with pytest.raises(ValueError, match="coefficient"):
                check_replay(cfg, dict(reduced, **{field: value}), k)
    with pytest.raises(ValueError, match="unknown"):
        check_replay(cfg, cfg, 0.5)


def test_expanded_sweep_requires_exact_original_comparison(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "ROOT", tmp_path)
    fixture = dict(
        parent="H",
        source_sha256="h",
        order="x",
        steps=4,
        lr=0.0002,
        inputs=7,
        labels=3,
        examples=2,
        size="expanded",
        replay_positions=8192,
        replay_targets=1024,
    )
    rows = []
    for name, weight in (
        ("trial", 0),
        ("trial-retain", 0.5),
        ("h-retain-050", 0.05),
        ("h-retain-005", 0.005),
    ):
        row = dict(fixture, name=name, kl=weight, sha256=name, text_change=0.3)
        if not weight:
            row.update(replay_positions=0, replay_targets=0)
        path = tmp_path / "runs" / name / "complete.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(dict(checkpoint_sha256=name, source=dict(sha256="h"))))
        rows.append(row)
    out = tmp_path / "audit" / "arithmetic_retention"
    out.mkdir(parents=True)
    (out / "expanded.json").write_text(json.dumps(rows[:2]))
    extra = out / "expanded-weaker.json"
    extra.write_text(json.dumps(rows))
    assert report.arithmetic_retention_records() == rows
    extra.write_text(json.dumps([*rows[:-1], dict(rows[-1], replay_targets=2)]))
    with pytest.raises(ValueError, match="replay budget"):
        report.arithmetic_retention_records()
    extra.write_text(json.dumps([dict(rows[0], text_change=1), *rows[1:]]))
    with pytest.raises(ValueError, match="comparison"):
        report.arithmetic_retention_records()
