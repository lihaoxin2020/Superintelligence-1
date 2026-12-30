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
