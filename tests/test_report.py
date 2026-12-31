import pytest

from climb.report import loop_timing


def test_loop_clock_counts_evaluation_and_save_once_each():
    # The second clock already includes the first two seconds of evaluation.
    rows = [
        {"time/segment_s": 5, "eval/seconds": 2},
        {"time/segment_s": 11, "time/checkpoint_s": 7, "eval/seconds": 3},
        {"time/segment_s": 6, "time/checkpoint_s": 2},
        {"time/segment_s": 10},
    ]
    assert loop_timing(rows, {2}) == [7, 21, 29, 31]
    with pytest.raises(ValueError, match="restart"):
        loop_timing(rows, set())


def test_short_segment_can_restart_with_longer_first_update():
    rows = [{"time/segment_s": 2, "time/checkpoint_s": 1}, {"time/segment_s": 50}]
    assert loop_timing(rows, {1}) == [3, 53]


def test_only_observed_steps_are_compared_in_event_histories():
    from climb.verify import check_history

    rows = [{"progress/step": i} for i in (1, 2, 3)]
    rows[1]["time/checkpoint_s"] = 17.0
    keys = ["progress/step", "time/checkpoint_s"]
    nulls = [{"time/checkpoint_s": None, **row} for row in rows]
    assert check_history(nulls, rows, keys) == 1
    assert check_history(rows, rows, keys) == 1
    assert check_history(rows[1:2], rows, keys) == 1
    with pytest.raises(ValueError, match="partial"):
        check_history(nulls, [dict(row, loss=0.1) for row in rows], keys + ["loss"])
    with pytest.raises(ValueError, match="expected 1"):
        check_history(rows[:1], rows, keys)
    with pytest.raises(ValueError, match="mismatch at 2"):
        check_history([{"progress/step": 2, "time/checkpoint_s": 15.0}], rows, keys)
    with pytest.raises(ValueError, match="mismatch at 2"):
        check_history([{"progress/step": 3, "time/checkpoint_s": 17.0}], rows, keys)


def test_ten_billion_is_a_proposal_separate_from_training(tmp_path, monkeypatch):
    import json
    from climb import report

    monkeypatch.setattr(report, "ROOT", tmp_path)
    key = "extended-2500000000-1337"
    folder = tmp_path / "corpus" / key
    folder.mkdir(parents=True)
    supply = {"big": 2_500_000_000, "procedural": 40_000_000, "cosmo2": 300_000_000}
    pools = {k: {"tokens": n} for k, n in supply.items()}
    (folder / "manifest.json").write_text(json.dumps(dict(pools=pools)))
    recipes = [
        dict(stream=key, source=k, dataset=k, url="", phase1=a, phase2=b)
        for k, a, b in [
            ("big", 1_575_000_000, 675_000_000),
            ("cosmo2", 175_000_000, 45_000_000),
            ("procedural", 0, 30_000_000),
        ]
    ]
    targets = {r["source"]: r for r in report.ten_billion_plan(recipes)}
    assert sum(t["target"] for t in targets.values()) == 10_000_000_000
    assert targets["cosmo2"]["target"] == 970_000_000
    assert targets["procedural"]["target"] == 30_000_000
    assert targets["procedural"]["minimum_shortfall"] == 0
    assert targets["cosmo2"]["minimum_shortfall"] == 670_000_000
    assert recipes[1]["phase2"] == 45_000_000
    assert report.ten_billion_plan([]) == []


def test_history_partitions_preserve_missing_events_and_every_logged_key():
    from climb.verify import history_columns, check_history

    a = {
        "utc": "today",
        "progress/step": 1,
        "progress/tokens": 100000000,
        "optim/lr": 0.01,
        "train/loss": 3.2,
        "speed/step_s": 1.03,
    }
    b = {**a, "progress/step": 2, "runtime/micro": 16, "runtime/accumulation": 4}
    c = {
        **b,
        "progress/step": 3,
        "eval/seconds": 2.1,
        "val/mean_loss": 3.0,
        "ppl/wiki": 20.0,
        "time/checkpoint_s": 1.5,
    }
    d = {**a, "progress/step": 4, "time/checkpoint_s": 0.25}
    dense, events = history_columns([a, b, c, d])
    assert set(dense) == set(a) - {"utc"}
    assert events == {
        "runtime": ["runtime/accumulation", "runtime/micro"],
        "writes": ["time/checkpoint_s"],
        "validation": ["eval/seconds", "ppl/wiki", "val/mean_loss"],
    }
    assert check_history([a, b, c, d], [a, b, c, d], dense) == 4
    with pytest.raises(ValueError, match="partial local"):
        history_columns([a, {**a, "val/mean_loss": 2.3}, c])
    with pytest.raises(ValueError, match="missing training metric"):
        history_columns([a, {**b, "optim/grad_norm": 0.1}, c])
    with pytest.raises(ValueError, match="required columns"):
        history_columns([{"progress/step": 1}])
    x = {**a, "progress/generated": 100000000}
    with pytest.raises(ValueError, match="mismatch"):
        check_history(
            [{**x, "progress/generated": x["progress/generated"] + 1}],
            [x],
            ["progress/step", "progress/generated"],
        )


def test_paired_counts_show_churn_on_unchanged_score():
    from climb.report import paired_counts

    counts = dict(n=299, wins=28, losses=28, reference=74 / 299, candidate=74 / 299, delta=0)
    assert paired_counts(counts) == dict(wins=28, losses=28, both_correct=46, neither_correct=197)
    assert paired_counts(dict(counts, wins=6, losses=5, candidate=75 / 299, delta=1 / 299))["both_correct"] == 69
    assert paired_counts(dict(delta=-0.15)) == {}
    for problem in (dict(wins=35), dict(losses=-1), dict(wins=80, losses=80), dict(delta=0.5)):
        with pytest.raises(ValueError, match="paired"):
            paired_counts(dict(counts, **problem))
