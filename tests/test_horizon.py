import json
import math

import pytest
import torch

from climb import horizon
from climb.paired import compare_blocks
from climb.runtime import DEV
from train import _lr_multiplier


def test_saved_prefix_survives_checkpoint_rotation(tmp_path, monkeypatch):
    monkeypatch.setattr(horizon, "run_dir", lambda name: tmp_path / name)
    source = tmp_path / "long"
    source.mkdir()
    meta = dict(run_id="same", dataset=dict(sha256="abc"), args=dict(name="long"))
    (source / "run.json").write_text(json.dumps(dict(id="same")))
    (source / "training.json").write_text(json.dumps(meta))
    journal = source / "metrics.jsonl"
    row = {"progress/step": 1, "progress/tokens": 128, "train/loss": 3.0}
    journal.write_text(json.dumps(row) + "\n" + '{"unfinished":')
    state = dict(
        step=1,
        stage="pretrain",
        complete=False,
        tokens_seen=128,
        adam={},
        muon={},
        metrics={**row, "sha256_data": "abc"},
    )
    torch.save(state, source / "latest.pt")
    with pytest.raises(ValueError, match="checkpoint step"):
        horizon.pin("long", 2)
    horizon.pin("long", 1)
    copy = tmp_path / "prefix-long-1"
    assert (copy / "latest.pt").samefile(source / "latest.pt")
    torch.save(dict(state, step=2), source / "new.pt")
    (source / "new.pt").replace(source / "latest.pt")
    assert not (copy / "latest.pt").samefile(source / "latest.pt")
    assert horizon.inspect_snapshot(copy, source, 1)
    journal.write_text(json.dumps({**row, "train/loss": 4.0}) + "\n")
    with pytest.raises(ValueError, match="wrong update"):
        horizon.inspect_snapshot(copy, source, 1)


def replay(end):
    cfg = dict(lr=0.0048, muon_lr=0.0024, min_lr=0.00048, warmup_steps=100, cooldown_fraction=0.1)
    rows, original = [], []
    for step in range(3501, 4001):
        rate = _lr_multiplier(step, end, 100, 0.1, 0.1)
        row = {"progress/step": step, "progress/tokens": step * 131072, "train/labels": 130900}
        original.append(row)
        rows.append(
            {
                **row,
                "profile/step": step,
                "optim/lr": rate * cfg["lr"],
                "optim/muon_lr": rate * cfg["muon_lr"],
                "profile/loss": 2.5,
                "train/loss": 2.5,
            }
        )
    return rows, original, cfg


def test_schedule_uses_full_prefix_including_the_first_3500_steps():
    for end, n in ((4000, 100), (19074, 500)):
        rows, ref, cfg = replay(end)
        assert horizon.check_updates(rows, ref, cfg, end) == n
    assert math.isclose(replay(4000)[0][-1]["optim/muon_lr"], 0.00024)


@pytest.mark.parametrize(
    "key", ["train/labels", "progress/tokens", "optim/lr", "optim/muon_lr", "profile/step"]
)
def test_wrong_label_count_cursor_or_step_or_rate_rejected(key):
    rows, ref, cfg = replay(4000)
    rows[100][key] += 1
    with pytest.raises(ValueError):
        horizon.check_updates(rows, ref, cfg, 4000)


def test_paired_blocks_keep_all_validation_labels():
    a = {k: [[10, 5], [10, 5]] for k in DEV}
    b = {k: [[9, 5], [9, 5]] for k in DEV}
    result = compare_blocks(a, b, seed=417, reps=200)
    assert result["mean"]["delta"] == pytest.approx(-0.2)
    b[next(iter(DEV))][0][1] = 4
    with pytest.raises(ValueError, match="incompatible"):
        compare_blocks(a, b, seed=417, reps=200)


def test_prefix_plot_only_reads_verified_cursors(tmp_path, monkeypatch):
    from xml.etree import ElementTree as ET
    from climb import report
    from climb.figures import horizon_figure
    from climb.fetch import digest

    monkeypatch.setattr(report, "ROOT", tmp_path)
    assert report.prefix_schedule() == ([], [])
    dest = tmp_path / "audit" / "cooldown"
    dest.mkdir(parents=True)
    scores = compare_blocks({k: [[20, 10]] for k in DEV}, {k: [[19, 10]] for k in DEV}, seed=417, reps=10)
    runs = []
    for name, end in (("base", 19074), ("cool", 4000)):
        folder = tmp_path / "runs" / name
        folder.mkdir(parents=True)
        (folder / "run.json").write_text(json.dumps(dict(id=name, url="local")))
        (folder / "complete.json").write_text("{}")
        rows = replay(end)[0]
        with (folder / "metrics.jsonl").open("w") as out:
            for row in rows:
                row["profile/step_s"] = 1.0
                out.write(json.dumps(row) + "\n")
        runs.append(
            dict(
                id=name,
                matched=len(rows),
                journal=digest(folder / "metrics.jsonl"),
                results=digest(folder / "complete.json"),
            )
        )
    receipt = dict(
        control="base",
        candidate="cool",
        runs=runs,
        span=131072,
        start=3500,
        end=4000,
        stable_updates=100,
        control_minus_original=dict.fromkeys(scores, 0.0),
        effects=scores,
    )
    (dest / "prefix-cooldown-online.json").write_text(json.dumps(receipt))
    rates, effects = report.prefix_schedule()
    assert len(rates) == 1000 and effects[0]["domain"] == "mean"
    horizon_figure(dict(prefix_rates=rates, prefix_effects=effects), tmp_path)
    svg = ET.parse(tmp_path / "cooldown.svg")
    assert len(svg.findall(".//{*}polyline")) == 2
    assert "524,288,000" in "".join(svg.getroot().itertext())
    (tmp_path / "runs" / "base" / "metrics.jsonl").write_text("")
    with pytest.raises(ValueError, match="unverified"):
        report.prefix_schedule()
