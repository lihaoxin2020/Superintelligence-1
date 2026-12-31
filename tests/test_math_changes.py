import pytest
from climb.math_changes import transitions


def test_all_status_changes_account_for_the_net_gain():
    def grid(values):
        return [dict(id=i, valid=int(x != "m"), correct=int(x == "c")) for i, x in enumerate(values)]

    a, b = grid("mmwwwcccc"), grid("cwccmcmcw")
    tally = transitions(a, b)
    assert tally["missing_to_correct"] == 1 and tally["correct_to_missing"] == 1
    assert tally["net_missing"] == 0 and tally["net_wrong"] == tally["net_correct"] == 1
    assert sum(v for k, v in tally.items() if "_to_" in k) == len(a)
    assert transitions(b, a)["net_correct"] == -1
    with pytest.raises(ValueError, match="counts"):
        transitions(a, b[1:])
    with pytest.raises(ValueError, match="order"):
        transitions(a, b[::-1])
    b[0]["valid"] = 0
    with pytest.raises(ValueError, match="inconsistent"):
        transitions(a, b)


def test_changed_predictions_are_not_counted(tmp_path):
    import json
    from climb.fetch import digest
    from climb.math_changes import checked_scores

    folder = tmp_path / "runs" / "sample-math-dev"
    audit = tmp_path / "audit" / "evaluations"
    folder.mkdir(parents=True)
    audit.mkdir(parents=True)
    cfg = dict(suite="dev", model={"sha256": "abc"}, evaluator="fixed", commit="older")
    (folder / "run.json").write_text(json.dumps({"config": cfg}))
    log = folder / "metrics.jsonl"
    log.write_text("{}\n")
    entries = folder / "gsm8k-dev.json"
    entries.write_text('[{"id":0,"valid":1,"correct":1}]')
    receipt = dict(
        suite="dev",
        sha256="abc",
        evaluator="fixed",
        metrics=digest(log),
        predictions={"gsm8k-dev": digest(entries)},
    )
    (audit / (folder.name + "-online.json")).write_text(json.dumps(receipt))
    data, config = checked_scores(tmp_path, folder, "gsm8k-dev", "dev")
    assert data[0]["correct"] == 1 and "proxy" in config
    entries.write_text("[]")
    with pytest.raises(ValueError, match="changed after verification"):
        checked_scores(tmp_path, folder, "gsm8k-dev", "dev")
