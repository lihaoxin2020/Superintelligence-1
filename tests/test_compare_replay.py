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
    for change in (
        {"micro": 4},
        {"dynamic_muon": False},
        {"varlen_capacity": 80},
        {"route_kernel": True},
        {"pack_projections": True},
    ):
        file.write_text(json.dumps({**data, "replay": {**new, **change}}))
        assert not report.microbatch_replays()


def test_paired_replays_match_source_and_warmup():
    from climb.paired_replays import paired

    def run(times, grads, losses, **changes):
        rows = []
        for i, (sec, norm, loss) in enumerate(zip(times, grads, losses, strict=True), 1):
            rows.append(
                {
                    "profile/step": i + 5,
                    "progress/tokens": 131072 * (i + 5),
                    "profile/warmup": int(i == 1),
                    "profile/loss": loss,
                    "profile/grad_norm": norm,
                    "profile/step_s": sec,
                    "profile/peak_gib": 10,
                    "profile/reserved_gib": 12,
                }
            )
        cfg = dict(
            step=5,
            tokens_per_update=131072,
            cursor=655360,
            warmup=1,
            measure=2,
            micro=8,
            accumulation=8,
            checkpoint="f",
            data_hash="s",
            gpu="test",
            commit="a",
            seconds=times[1:],
            losses=losses,
            **changes,
        )
        for key in ("median_tps", "aggregate_tps"):
            cfg["result/" + key] = 131072 * 2 / sum(times[1:])
        return cfg, rows

    left, a = run([30.0, 1.0, 1.4], [1.0, 2.0, 1.0], [4.0, 3.0, 2.0])
    right, b = run([90.0, 0.8, 1.2], [1.02, 2.0, 1.01], [4.0, 3.01, 2.0], route_kernel=True)
    result = paired(left, right, a, b)
    assert result["speedup"] == pytest.approx(0.2)
    assert result["changed"] == ["route_kernel"] and result["faster_steps"] == 2
    assert result["first_loss_gap"] == 0 and result["max_loss_gap"] == pytest.approx(0.01)
    assert result["max_relative_norm_gap"] == pytest.approx(0.02)
    for k in ("gpu", "checkpoint", "data_hash", "step", "tokens_per_update", "warmup"):
        with pytest.raises(ValueError, match=k):
            paired(left, {**right, k: "mismatch"}, a, b)
    with pytest.raises(ValueError, match="grad_norm"):
        paired(left, right, a, [{**b[0], "profile/grad_norm": float("nan")}, *b[1:]])
    with pytest.raises(ValueError, match="time record"):
        paired(left, {**right, "seconds": [1.0, 1.0]}, a, b)
    with pytest.raises(ValueError, match="cursor mismatch"):
        paired(left, right, [{**a[0], "progress/tokens": 1}, *a[1:]], b)


def test_profile_table_requires_every_server_update(tmp_path, monkeypatch):
    import json
    from climb import report

    monkeypatch.setattr(report, "ROOT", tmp_path)
    directory = tmp_path / "audit" / "paired_replays"
    directory.mkdir(parents=True)
    record = dict(
        reference={"name": "abc", "server_rows": 34},
        candidate={"name": "xyz", "server_rows": 34},
        changed=["pack_projections"],
        warmup=4,
        measure=30,
    )
    (directory / "local.json").write_text(json.dumps(record))
    assert report.verified_profiles() == []
    file = directory / "trial-online.json"
    file.write_text(json.dumps(record))
    (row,) = report.verified_profiles()
    assert row["base_name"] == "abc" and row["trial_name"] == "xyz" and row["changed"] == "pack_projections"
    record["reference"]["server_rows"] = 33
    file.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="incomplete"):
        report.verified_profiles()
