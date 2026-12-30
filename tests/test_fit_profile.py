import copy

import pytest

from climb.fit_profile import paired


def two_profiles():
    cfg = dict(initial=dict(source="example", sha256="abc"), profile_steps=3, method="math", lr=0.001)
    rows = [
        {
            "progress/step": step,
            "progress/tokens": 50 * step,
            "progress/labels": 45 * step,
            "train/batch_examples": 2,
            "optim/lr": 0.001,
            "speed/step_s": sec,
            "speed/peak_allocated_gib": 12.1,
            "speed/peak_reserved_gib": 15.5,
            "train/loss": 0.25,
            "optim/grad_norm": 1.2,
        }
        for step, sec in enumerate([31, 1.5, 0.5], 1)
    ]
    start = (cfg, rows, dict(commit="code", allocator="standard"))
    other = copy.deepcopy(start)
    other[0]["loss_kernel"] = True
    for r, t in zip(other[1], [41, 0.75, 0.85], strict=True):
        r["speed/step_s"] = t
    return start, other


def test_compare_timed_prefix():
    a, b = two_profiles()
    result = paired(a, b, warmup=1)
    assert result["speedup"] == pytest.approx(0.25)
    assert result["positions"] == 100 and result["labels"] == 90
    assert result["faster_steps"] == 1
    assert result["reference"]["aggregate_tps"] == 50
    assert result["candidate"]["labels_per_s"] == pytest.approx(56.25)
    assert result["changed"] == ["loss_kernel"]
    assert result["reference"]["total_seconds"] == 33
    assert result["candidate"]["total_seconds"] == pytest.approx(42.6)
    assert result["candidate"]["warmup_seconds"] == 41
    assert result["saved_per_step"] == pytest.approx(0.2)
    assert result["estimated_break_even"] == pytest.approx(51)
    b[1][0]["speed/step_s"] = 3
    assert paired(a, b, 1)["estimated_break_even"] is None
    b[1][0]["speed/step_s"] = 41
    b[1][1]["speed/step_s"] = 3
    assert paired(a, b, 1)["estimated_break_even"] is None
    b[1][1]["speed/step_s"] = float("nan")
    with pytest.raises(ValueError, match="step time"):
        paired(a, b, 1)


def test_detect_different_work():
    a, b = two_profiles()
    b[0]["lr"] = 0.01
    with pytest.raises(ValueError, match="lr"):
        paired(a, b, 1)
    a, b = two_profiles()
    b[1][0]["progress/labels"] += 1
    with pytest.raises(ValueError, match="labels"):
        paired(a, b, 1)
    a, b = two_profiles()
    b[2]["commit"] = "different"
    with pytest.raises(ValueError, match="environment"):
        paired(a, b, 1)
