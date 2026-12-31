"""Run the extra comparison on synthetic outcomes without touching held-out questions."""
import copy
import pytest

from climb import scoreboard as board


def fake(left, right, tasks, seed, reps, *, omit=None):
    assert seed == 417 and reps == 10000
    assert right.startswith("new-") and left.startswith(("released-", "first-"))
    ans = {}
    for task in tasks:
        n = {"gsm8k": 1319, "math500": 500}.get(task, 20) - len((omit or {}).get((task, "test"), ()))
        extra = 1 if left.startswith("first-") else 0
        ans[task + "/" + board.METRICS[task]] = dict(
            n=n,
            reference=(8 + extra) / n,
            candidate=10 / n,
            wins=2 - extra,
            losses=0,
            delta=(2 - extra) / n,
            low=-1 / n,
            high=4 / n,
        )
    if "sciq" in tasks:
        vals = [ans[t + "/" + board.METRICS[t]] for t in board.SCIENCE]
        ans["science"] = {
            k: sum(r[k] for r in vals) / 3 for k in ("candidate", "reference", "delta", "low", "high")
        }
    return ans


def test_both_repeat_contrasts_use_identical_exclusions_without_more_primary_intervals(monkeypatch):
    tags = dict(reference="released", scratch="first", derivative="publicfit", scratch_repeat="new")
    roles = {s: tags.copy() for s in ("choices", "math")}
    monkeypatch.setattr(board, "compare_items", fake)
    omit = {("sciq", "test"): {4, 8}, ("gsm8k", "test"): {1}}
    rows = board.repeat_scores(roles, omit)
    assert len(rows) == 18 and all("wide_low" not in r and "filtered_wide_low" not in r for r in rows)
    assert {r["reference_model"] for r in rows} == {"released", "first"}
    assert {r["name"] for r in rows} == {"new"}
    science = [r for r in rows if r["task"] == "science"]
    assert all(r["filtered_n"] == 58 and r["excluded"] == 2 for r in science)
    gsm = [r for r in rows if r["task"] == "gsm8k"]
    assert all(r["filtered_n"] == 1318 and r["excluded"] == 1 for r in gsm)
    assert sorted(r["wins"] for r in gsm) == [1, 2]
    for bad in ("first", "released", "publicfit"):
        changed = copy.deepcopy(roles)
        for suite in changed.values():
            suite["scratch_repeat"] = bad
        with pytest.raises(ValueError):
            board.repeat_scores(changed, omit)
    del roles["math"]["scratch_repeat"]
    with pytest.raises(ValueError):
        board.repeat_scores(roles, omit)
    del roles["choices"]["scratch_repeat"]
    assert board.repeat_scores(roles, omit) == []


def test_export_reconciles_both_references_and_the_sealed_recipe(tmp_path, monkeypatch):
    from climb import report
    from climb.fetch import digest
    from climb.runtime import write_json

    monkeypatch.setattr(report, "ROOT", tmp_path)
    monkeypatch.setattr(board, "compare_items", fake)
    tags = dict(reference="released", scratch="first", derivative="other", scratch_repeat="new")
    roles = dict(choices=tags, math=tags)
    root = tmp_path / "audit"
    root.mkdir()
    assert report.repeat_records([]) == ([], [])
    extra = board.repeat_scores(roles, {("sciq", "test"): {4}, ("gsm8k", "test"): {9}})
    tests = []
    for r in extra:
        model = r["reference_model"]
        tests.append(
            dict(
                name=model,
                task=r["task"],
                candidate=r["reference"],
                filtered_candidate=r["filtered_reference"],
                excluded=r["excluded"],
            )
        )
        if model == "released":
            tests.append(r.copy())
    a, b = dict(name="first", sha256="one"), dict(name="new", sha256="two")
    write_json(root / "selection.json", dict(roles=roles, models={"first": a, "new": b}))
    write_json(root / "finalists.json", dict(roles=roles))
    plan = root / "repeat-recipe.json"
    write_json(plan, dict(finalists=digest(root / "finalists.json")))
    write_json(
        root / "repeat-recipe-verified.json",
        dict(plan=digest(plan), primary=a, repeat=b, history=[{"stage": "ok"}]),
    )
    write_json(root / "scoreboard.json", dict(repeat_scores=extra))
    assert report.repeat_records(tests) == (extra, [{"stage": "ok"}])
    extra[-1]["filtered_reference"] += 0.01
    write_json(root / "scoreboard.json", dict(repeat_scores=extra))
    with pytest.raises(ValueError, match="prompt filter"):
        report.repeat_records(tests)
    write_json(plan, dict(changed=True))
    with pytest.raises(ValueError, match="plan changed"):
        report.repeat_records(tests)
