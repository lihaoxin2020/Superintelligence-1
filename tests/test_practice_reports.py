from itertools import combinations
import json

import pytest

from climb import report
from climb.fetch import digest
from climb.number_eval import KEYS, NAMES


def fixture(folder, file, value):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / file
    path.write_text(json.dumps(value))
    return digest(path)


def test_number_export_checks_every_cell_and_paired_decision(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "ROOT", tmp_path)
    assert report.numeral_records() == ([], [])
    audit = tmp_path / "audit" / "numerals-dev"
    study = dict(records=[], effects=[], source=fixture(audit, "verified.json", {}), seed=1, reps=100)
    for name in NAMES:
        directory = tmp_path / "runs" / (name + "-numerals")
        fixture(tmp_path / "runs" / name, "complete.json", dict(checkpoint_sha256=name))
        values = {"pairs/n": 1024, "pairs/both": 0.25}
        outputs = fixture(directory, "outputs.jsonl", [])
        study["records"].append(
            dict(
                name=name,
                model=name,
                summary=values,
                receipt=fixture(directory, "complete.json", dict(outputs=outputs, result=values)),
                answers=fixture(directory, "answers.json", []),
                run=fixture(directory, "run.json", dict(id=name)),
                wandb=dict(id=name, state="finished", matched=2),
            )
        )
    for a, b in combinations(NAMES, 2):
        study["effects"].extend(dict(reference=a, candidate=b, metric=k, delta=0) for k in KEYS)
    fixture(audit, "results.json", study)
    scores, changes = report.numeral_records()
    assert [r["both"] for r in scores] == [0.25] * 3 and len(changes) == 15
    fixture(audit, "results.json", dict(study, effects=study["effects"][:-1]))
    with pytest.raises(ValueError, match="missing"):
        report.numeral_records()
    fixture(audit, "results.json", study)
    fixture(directory, "outputs.jsonl", [{"changed": True}])
    with pytest.raises(ValueError, match="changed"):
        report.numeral_records()


def test_fraction_export_distinguishes_model_names_and_scores(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "ROOT", tmp_path)
    assert report.fraction_records() == []
    item = dict(reference="a", candidate="b", seed=123, reps=100, inputs={}, results={}, pattern="quarter")
    for suite, task, n in (("dev", "gsm8k-dev", 512), ("proxy", "openmath-proxy", 1024)):
        item["inputs"][task] = [
            fixture(tmp_path / "runs" / f"{k}-math-{suite}", task + ".json", []) for k in ("a", "b")
        ]
        item["results"][task] = dict(
            mentioned=dict(n=100, reference=0.1, candidate=0.2),
            other=dict(n=n - 100, reference=0.4, candidate=0.3),
            interaction=dict(delta=0.2),
        )
    fixture(tmp_path / "audit" / "fractions", "b-vs-a.json", item)
    rows = report.fraction_records()
    assert len(rows) == 6 and rows[0]["reference_name"] == "a" and rows[0]["reference"] == 0.1
    audit = dict(
        totals={"gsm8k-dev": 512, "openmath-proxy": 1024},
        excluded={"gsm8k-dev": [7], "openmath-proxy": [5]},
    )
    assert not rows[0]["filtered"]
    item["screen"] = fixture(tmp_path / "audit", "near-math.json", audit)
    for result in item["results"].values():
        result["mentioned"]["n"] = 99
    fixture(tmp_path / "audit" / "fractions-filtered", "b-vs-a.json", item)
    both = report.fraction_records()
    assert len(both) == 12 and both[6]["filtered"] and both[6]["n"] == 99
    fixture(tmp_path / "audit", "near-math.json", {})
    with pytest.raises(ValueError, match="screening"):
        report.fraction_records()
    fixture(tmp_path / "runs" / "a-math-dev", "gsm8k-dev.json", [0])
    with pytest.raises(ValueError, match="changed"):
        report.fraction_records()
