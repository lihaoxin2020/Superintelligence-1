"""Use only artificial outcomes to exercise reporting before the evaluation slate is frozen."""
import numpy as np
import pytest

from climb import scoreboard as board


def pair(n, wins, losses):
    return dict(n=n, wins=wins, losses=losses)


def test_adjusted_intervals_equal_task_weights():
    rng = np.random.default_rng(91)
    # Perfect gain in a small stratum, perfect loss in a larger stratum.
    r = board.wide_interval([pair(40, 40, 0), pair(600, 0, 600), pair(10, 0, 0)], rng, 500)
    assert r == dict(wide_level=0.9875, wide_low=0.0, wide_high=0.0, check_delta=0.0)
    r = board.wide_interval([pair(200, 20, 30)], rng, 5000)
    assert r["wide_low"] < r["check_delta"] < r["wide_high"]
    assert r["check_delta"] == pytest.approx(-0.05)
    with pytest.raises(ValueError):
        board.wide_interval([pair(12, 10, 4)], rng)


def test_same_model_on_headlines_and_separate_specialists():
    roles = dict(reference="released", scratch="a", derivative="b")
    r = board.common(dict(choices={**roles, "extra": "s"}, math=roles))
    assert r["a"]["suites"] == ["choices", "math"] and r["s"]["suites"] == ["choices"]
    with pytest.raises(ValueError, match="same weights"):
        board.common(dict(choices=roles, math={**roles, "scratch": "c"}))


def fixture():
    models = {}
    jobs = {}

    def add(name, kind, parent=None, amount=100, components=None):
        m = dict(kind=kind, params=99, sha256=name, parent=parent)
        if kind == "blend":
            m["components"] = components
        elif kind != "release":
            m["positions" if parent else "tokens"] = amount
            jobs[name] = dict(
                status="matched",
                checkpoint=name,
                tokens=amount,
                labels=12,
                active_s=7,
                replay=20,
                generated=180 if kind == "rloo" else 0,
            )
        models[name] = m

    add("released", "release")
    add("start", "pretrain", amount=2500)
    add("extra", "continuation", "start", 500)
    for k, base in (("a", "extra"), ("b", "released")):
        add(k + "1", "math", base)
        add(k + "2", "rloo", k + "1", 60)
        add(k + "3", "science", base, 80)
        add(k, "blend", base, components={k + "2": 1, k + "3": 0.5})
    return models, jobs


def test_shared_parent_counted_once():
    models, jobs = fixture()
    a = board.budgets("a", models, jobs)
    assert (a["pretraining"], a["input_positions"], a["training_labels"]) == (3000, 240, 36)
    assert (a["public_parent"], a["local_active_s"], a["generated_actions"]) == (False, 35, 180)
    b = board.budgets("b", models, jobs)
    assert b["public_parent"] and b["pretraining"] == 20_000_000_000 and b["local_active_s"] == 21
    jobs["a3"]["status"] = "pending"
    with pytest.raises(ValueError, match="unchecked"):
        board.budgets("a", models, jobs)


def test_report_uses_same_greedy_predictions_and_resampling(monkeypatch, tmp_path):
    models, jobs = fixture()
    tags = dict(reference="released", scratch="a", derivative="b")
    record = dict(roles=dict(choices=tags, math=tags), models=models)

    def comparison(left, right, items, seed, reps):
        assert seed == 417 and reps == 10_000
        scores = {}
        for task in items:
            n = {"gsm8k": 1319, "math500": 500}.get(task, 12)
            wins = int(right != left)
            scores[task + "/" + board.METRICS[task]] = dict(
                n=n,
                wins=wins,
                losses=0,
                delta=wins / n,
                low=0.0,
                high=2 / n,
                candidate=(6 + wins) / n,
                reference=6 / n,
            )
        if "sciq" in items:
            scores["science"] = dict(
                delta=wins / n, low=0.0, high=2 / n, candidate=(6 + wins) / n, reference=6 / n
            )
        return scores

    monkeypatch.setattr(board, "compare_items", comparison)
    monkeypatch.setattr(board, "text_loss", lambda name, digest: 2.0)
    groups, rows = board.compile_results(record, jobs)
    from climb import figures, report
    from climb.fetch import digest
    from climb.runtime import write_json
    from xml.etree import ElementTree

    monkeypatch.setattr(report, "ROOT", tmp_path)
    assert report.official_scores() == ([], [])
    d = tmp_path / "audit"
    d.mkdir()
    ticket = d / "selection.json"
    write_json(ticket, dict(models=models, runs={r["name"]: {"model": r["name"]} for r in groups}))
    scores = dict(models=groups, tests=rows, selection=digest(ticket))
    write_json(d / "scoreboard.json", scores)
    assert report.official_scores() == (groups, rows)
    figures.final_intervals(dict(final_tests=rows), tmp_path)
    assert ElementTree.parse(tmp_path / "outcomes.svg").getroot().tag.endswith("svg")
    write_json(ticket, {})
    with pytest.raises(ValueError, match="frozen"):
        report.official_scores()
    assert len(groups) == 3 and len(rows) == 27
    assert {r["task"] for r in rows if "wide_low" in r} == {"science", "gsm8k"}
    assert sum("wide_low" in r for r in rows) == 4
    assert all(r["correct"] == 7 for r in rows if "correct" in r and r["name"] != "released")
