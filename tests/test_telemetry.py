import pytest

from climb.telemetry import summarize


def test_separate_device_utilization_from_used_memory_and_skip_gaps():
    rows = [
        {
            "_timestamp": t,
            "system.gpu.0.gpu": util,
            "system.gpu.0.energyJoules": energy,
            "system.gpu.0.memoryAllocatedBytes": mem * 2**30,
        }
        for t, util, energy, mem in [
            (0, 0, 100, 4),
            (15, 99, 6100, 21),
            (30, 100, 12100, 22),
            (155, 99, 25000, 22),
            (170, None, 5000, 8),
            (185, 99, 10000, 21),
        ]
    ]
    r = summarize(rows[::-1])
    assert r["samples"] == 6 and r["utilization_pct_n"] == 5
    assert r["utilization_pct_median"] == 99
    assert r["used_gib_max"] == 22
    assert r["covered_s"] == 45 and r["sampled_span_s"] == 185
    assert r["gpu_kwh"] == pytest.approx(17000 / 3_600_000)
    assert summarize([]) == {}
