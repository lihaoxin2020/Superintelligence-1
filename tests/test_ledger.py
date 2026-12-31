import json

import pytest

from climb.fetch import digest
from climb.ledger import completed
from climb.verify import config_match


def save(path, value):
    path.write_text(json.dumps(value) + "\n")


def fixture(tmp):
    folder = tmp / "runs" / "trial"
    folder.mkdir(parents=True)
    audit = tmp / "audit" / "runs"
    audit.mkdir(parents=True)
    step = {
        "progress/step": 1,
        "progress/tokens": 10,
        "speed/step_s": 0.5,
        "train/labels": 8,
        "train/loss": 2.1,
    }
    cfg = {"parameters": 120, "steps": 1, "seed": 12}
    info = {"id": "abc", "url": "https://example.org/runs/abc", "config": cfg}
    save(folder / "run.json", info)
    save(folder / "metrics.jsonl", dict(utc="today", **step))
    (folder / "latest.pt").write_bytes(b"model data")
    sha = digest(folder / "latest.pt")
    save(folder / "complete.json", dict(checkpoint_sha256=sha, **step))
    remote = dict(
        id=info["id"],
        url=info["url"],
        state="finished",
        matched=1,
        config_keys=sorted(cfg),
        keys=list(step),
        events={},
        device={"gpu_kwh": 0.1},
    )
    record = dict(
        name="trial",
        sha256=sha,
        steps=1,
        tokens=10,
        labels=8,
        train_seconds=0.5,
        parameters=cfg["parameters"],
        wandb=remote,
        metadata=digest(folder / "run.json"),
        metrics=digest(folder / "metrics.jsonl"),
    )
    path = audit / "trial-online.json"
    save(path, record)
    return folder, path, record


def test_strict_ledger_checks_the_stored_file_and_receipts(tmp_path):
    folder, path, record = fixture(tmp_path)
    assert len(completed(tmp_path, strict=True, weights=True)) == 1
    row = completed(tmp_path)[0]
    assert row["status"] == "matched" and row["scalars"] == 5 and row["matched"] == 1
    (folder / "latest.pt").write_bytes(b"other")
    with pytest.raises(ValueError, match="changed checkpoint"):
        completed(tmp_path, weights=True)
    record["wandb"]["keys"].remove("train/loss")
    save(path, record)
    with pytest.raises(ValueError, match="unchecked measurements"):
        completed(tmp_path)
    path.unlink()
    assert completed(tmp_path)[0]["status"] == "pending"
    with pytest.raises(ValueError, match="verify with"):
        completed(tmp_path, strict=True)


@pytest.mark.parametrize("filename", ["metrics.jsonl", "run.json"])
def test_ledger_cannot_reuse_receipts_with_changed_local_files(tmp_path, filename):
    folder, _, _ = fixture(tmp_path)
    p = folder / filename
    p.write_text(" " + p.read_text())
    with pytest.raises(ValueError, match="changed since"):
        completed(tmp_path)


def test_match_all_nonempty_nested_configuration_values():
    local = {"pool": {"records": 2, "dropped": {}}}
    assert config_match(local, local) == []
    assert config_match(local, {"pool": {"records": 2}}) == ["pool.dropped"]
    for remote in (
        {},
        {"pool": {}},
        {"pool": {"records": 3}},
        {"pool": {"records": 2, "dropped": {"bad": 1}}},
    ):
        with pytest.raises(ValueError, match="configuration"):
            config_match(local, remote)
    with pytest.raises(ValueError, match="configuration"):
        config_match({"pool": {"records": []}}, {"pool": {}})


def test_effort_separates_sampled_actions_inputs_and_incomplete_measurements():
    from climb.report import effort

    a = dict(
        name="A",
        run_id="1",
        method="pretrain",
        status="matched",
        steps=100,
        tokens=1000,
        labels=991,
        replay=0,
        generated=0,
        active_s=4.5,
        scalars=150,
        covered_s=3.2,
        gpu_kwh=0.01,
    )
    b = dict(
        a,
        name="B",
        run_id="2",
        method="rloo",
        steps=2,
        tokens=200,
        labels=120,
        replay=60,
        generated=600,
        active_s=1,
        covered_s=None,
        gpu_kwh=None,
    )
    waiting = dict(a, name="C", run_id="3", status="pending")
    assert effort([waiting]) == []
    p, r, total = effort([a, b, waiting])
    assert p["method"] == "pretrain" and r["method"] == "rloo"
    assert r["gpu_kwh"] is None and r["metered_runs"] == 0
    assert total == dict(
        method="all",
        runs=2,
        steps=102,
        tokens=1200,
        labels=1111,
        replay=60,
        generated=600,
        active_s=5.5,
        scalars=300,
        metered_runs=1,
        covered_s=3.2,
        gpu_kwh=0.01,
    )
    with pytest.raises(ValueError, match="duplicate"):
        effort([a, dict(b, run_id="1")])
    with pytest.raises(ValueError, match="coverage"):
        effort([dict(a, covered_s=0)])
    with pytest.raises(ValueError, match="unaccounted"):
        effort([dict(a, method="unregistered")])
