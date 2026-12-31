"""Check both rates and every target at the transition to the second reading list."""
import pytest

from climb.cooldown_length import compare_steps, verify_config
from train import _lr_multiplier


def history(fraction):
    rows = []
    for i in range(1, 3816):
        scale = _lr_multiplier(i, 3815, 100, 0.1, fraction)
        rows.append(
            {
                "progress/step": i,
                "progress/tokens": min(i * 131072, 500_000_000),
                "progress/phase": 1 + int(i > 2670),
                "train/labels": 10000 + i,
                "optim/lr": 0.0048 * scale,
                "optim/muon_lr": 0.0024 * scale,
            }
        )
    return rows


def test_schedule_and_both_optimizers_agree():
    a, b = history(0.10), history(0.30)
    result = compare_steps(a, b)
    assert 0.49 < result["phase_two_ratio"] < 0.51
    assert 0.86 < result["total_ratio"] < 0.89
    for key in a[0]:
        bad = list(b)
        bad[2670] = {**bad[2670], key: 0}
        with pytest.raises(ValueError):
            compare_steps(a, bad)
    with pytest.raises(ValueError):
        compare_steps(a, a)
    with pytest.raises(ValueError):
        compare_steps(a, b[:-1])


def test_only_cooldown_changes():
    cfg = dict(seed=1337, recipe="extended", micro=16, cooldown=0.1, data_hash="abc")
    new = dict(cfg, cooldown=0.30)
    verify_config(cfg, new, "cooldown")
    for change in (dict(seed=7331), dict(micro=8), dict(data_hash="def"), dict(cooldown=0.20)):
        with pytest.raises(ValueError):
            verify_config(cfg, dict(new, **change), "cooldown")
