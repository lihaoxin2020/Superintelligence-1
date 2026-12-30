import json
from xml.etree import ElementTree as ET

import pytest

from climb import figures, report
from climb.confirm_rates import CONTRASTS
from climb.fetch import digest


def put(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x) + "\n")


def test_incomplete_and_checked_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "ROOT", tmp_path)
    assert report.rate_confirmation() == ([], [])
    arms = []
    for name in ("b", "g", "d", "r"):
        arms.append(dict(name=name, checkpoint=name, mean_loss=2.6, science=0.51))
        put(
            tmp_path / "runs" / name / "complete.json",
            dict(checkpoint_sha256=name, sha256_data="stream", **{"val/mean_loss": 2.6}),
        )
        put(tmp_path / "runs" / (name + "-dev") / "complete.json", dict(metrics={"science/score": 0.51}))
    effects = {
        key: {domain: dict(delta=-0.01, low=-0.04, high=0.02) for domain in ("mean", "science")}
        for key in CONTRASTS
    }
    put(tmp_path / "audit" / "rate-confirmation.json", dict(data_hash="stream", arms=arms, effects=effects))
    models, rows = report.rate_confirmation()
    assert arms == models and len(rows) == 10
    figures.rate_confirmation(dict(confirmed=models, confirmation_effects=rows), tmp_path)
    assert ET.parse(tmp_path / "confirmation.svg").getroot().tag.endswith("svg")
    put(tmp_path / "runs" / "r-dev" / "complete.json", dict(metrics={"science/score": 0.5}))
    with pytest.raises(ValueError, match="changed rate"):
        report.rate_confirmation()


def test_replay_receipts(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "ROOT", tmp_path)
    assert report.spike_rows() == ([], [])
    folder = tmp_path / "audit" / "spike-probe"
    put(
        folder / "inputs.json",
        dict(
            rows=[
                dict(
                    step=1,
                    labels=20,
                    documents=3,
                    source="wiki",
                    top_share=0.5,
                    max_id_share=0.25,
                    byte_share=0.01,
                    repeat_share=0.1,
                )
            ]
        ),
    )
    streams = digest(folder / "inputs.json")
    result = dict(name="g08-test", url="", median=0.1, n=1, observations=[dict(step=1, norm=4)])
    put(folder / "results.json", dict(inputs=streams, runs=[result]))
    put(tmp_path / "runs" / "g08-test" / "metrics.jsonl", {"optim/grad_norm": 4})
    for name, st in [("g08-gradient-f64", 750), ("g09-gradient-f64", 0)]:
        d = tmp_path / "runs" / name
        put(d / "run.json", dict(id=name, url=""))
        put(
            d / "complete.json",
            dict(
                config=dict(dataset_stats=streams, checkpoints={str(st): dict(parent=name, sha256="sha")}),
                results={"1": dict(norm=4, main=3.9, remaining=0.1, main_labels=10, labels=20)},
            ),
        )
        put(
            folder / (name + "-online.json"),
            dict(sha256=digest(d / "complete.json"), run=digest(d / "run.json"), wandb=dict(id=name)),
        )
    rows, splits = report.spike_rows()
    assert rows[0]["norm"] == 4 and len(splits) == 2
    figures.spike_figure(dict(attributions=splits), tmp_path)
    assert ET.parse(tmp_path / "gradients.svg").getroot().tag.endswith("svg")
    put(tmp_path / "runs" / "g08-gradient-f64" / "complete.json", {})
    with pytest.raises(ValueError, match="stale gradient"):
        report.spike_rows()


def test_passage_table_needs_verified_input_and_control(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "ROOT", tmp_path)
    folder = tmp_path / "audit" / "continuation"
    assert report.earlier_passages() == []
    put(folder / "paired.json", {"paired": True})
    fingerprint = digest(folder / "paired.json")
    proof = dict(
        selection=fingerprint,
        matched_masks=True,
        hashes={"fresh": "new", "repeat": "old"},
        labels=90,
        documents=10,
    )
    put(folder / "verified.json", proof)
    for k, v in proof["hashes"].items():
        put(tmp_path / "audit" / f"{k}-500000000-1337" / "summary.json", dict(sha256=v, labels=90))
    rows = [dict(source=k, n=12, repeat=12, fresh=2) for k in ("all", "wiki")]
    study = dict(source=fingerprint, width=64, stats=rows)
    put(folder / "passages.json", study)
    table = report.earlier_passages()
    assert len(table) == 2 and table[0]["documents"] == 10 and table[0]["dataset"] == "All sources"
    rows[1]["repeat"] = 11
    put(folder / "passages.json", study)
    with pytest.raises(ValueError, match="control"):
        report.earlier_passages()


def test_shortlist_requires_eligible_branches(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "ROOT", tmp_path)
    assert report.specialist_records() == []
    folder = tmp_path / "audit" / "shortlist"
    rows = [dict(base="h", name=n, sha256=n, selected=True, eligible=True) for n in ("m", "s")]
    for r in rows:
        put(tmp_path / "runs" / r["name"] / "complete.json", dict(checkpoint_sha256=r["sha256"]))
    plan = dict(rows=rows, selection={"science": "s", "math": "m"}, base="h")
    put(folder / "h.json", plan)
    assert report.specialist_records() == rows
    rows[0]["eligible"] = False
    put(folder / "h.json", plan)
    with pytest.raises(ValueError, match="wrong specialists"):
        report.specialist_records()


def test_report_html_has_unique_ids():
    import re
    from pathlib import Path

    template = Path(report.__file__).with_name("dashboard.html").read_text()
    ids = re.findall(r'\bid="([A-Za-z0-9_-]+)"', template)
    assert len(ids) > 40 and len(ids) == len(set(ids))
