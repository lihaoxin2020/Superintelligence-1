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
