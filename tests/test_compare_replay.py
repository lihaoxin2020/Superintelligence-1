import pytest

from climb.compare_replay import compare_updates, summarize


def test_replay_cursors_and_warmups():
    cfg = dict(
        step=10, tokens_per_update=131072, cursor=10 * 131072, micro=8, accumulation=8, warmup=1, measure=2
    )
    orig, replay = [], []
    for i, t in enumerate((50, 1.2, 1.0)):
        step = i + 11
        orig.append(
            {
                "progress/step": step,
                "progress/tokens": step * 131072,
                "runtime/micro": 4,
                "runtime/accumulation": 16,
                "train/loss": 1.0,
                "speed/step_s": t,
                "speed/peak_allocated_gib": 10,
                "speed/peak_reserved_gib": 11,
            }
        )
        replay.append(
            {
                "profile/step": step,
                "progress/tokens": step * 131072,
                "profile/warmup": i == 0,
                "profile/loss": 1.0001,
                "profile/step_s": t * 0.8,
                "profile/peak_gib": 19,
                "profile/reserved_gib": 20,
            }
        )
    results = compare_updates(orig, replay, cfg)
    assert results["reference"]["aggregate_tps"] == pytest.approx(131072 / 1.1)
    assert results["median_speedup"] == pytest.approx(0.25)
    assert results["max_loss_gap"] == pytest.approx(0.0001)
    assert results["start_step"] == 12 and results["end_step"] == 13
    with pytest.raises(ValueError, match="incomplete"):
        compare_updates(orig, replay[1:], cfg)
    orig[1]["progress/tokens"] += 1
    with pytest.raises(ValueError, match="cursor"):
        compare_updates(orig, replay, cfg)


def test_require_finite_timings():
    for x in ([], [0, 1], [float("nan")]):
        with pytest.raises(ValueError):
            summarize(x, 131072)


def test_display_only_like_for_like_microbatch_replays(tmp_path, monkeypatch):
    import json
    from climb import report

    monkeypatch.setattr(report, "ROOT", tmp_path)
    directory = tmp_path / "audit" / "replays"
    directory.mkdir(parents=True)
    source = tmp_path / "runs" / "pilot"
    source.mkdir(parents=True)
    (source / "training.json").write_text(json.dumps({"args": {"compile": True, "dynamic_muon": True}}))
    base = dict(
        name="pilot", steps=30, captured_steps=30, micro=4, aggregate_tps=100, peak_gib=9, reserved_gib=10
    )
    new = dict(
        name="trial",
        url="local",
        micro=8,
        aggregate_tps=101,
        peak_gib=18,
        reserved_gib=20,
        dynamic_muon=True,
        varlen_capacity=None,
    )
    data = dict(
        reference=base,
        replay=new,
        measured_tokens=30 * 131072,
        checkpoint="abc",
        start_step=255,
        end_step=284,
        speedup=0.01,
        median_speedup=0.02,
        max_loss_gap=0.001,
    )
    file = directory / "experiment.json"
    file.write_text(json.dumps(data))
    assert report.microbatch_replays()[0]["replay_tps"] == 101
    for change in ({"micro": 4}, {"dynamic_muon": False}, {"varlen_capacity": 80}):
        file.write_text(json.dumps({**data, "replay": {**new, **change}}))
        assert not report.microbatch_replays()
