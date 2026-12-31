import numpy as np
import pytest

from climb.runtime import EOS
from climb.window_replay import layout, observations, verify_rows


CFG = dict(
    micro_batch_size=2,
    grad_accum_steps=2,
    max_seq_len=8,
    total_tokens=32 * 64,
    phase1_fraction=0.5,
    warmup_steps=8,
    cooldown_fraction=0.125,
)


def test_both_orders_preserve_lookahead_and_label_count():
    data = np.arange(32 * 64 + 1, dtype="<u2")
    offset = 8 * 32
    data[offset : offset + 8 : 2] = EOS
    data[offset + 31] = EOS
    data[offset + 56] = EOS
    data[offset + 128] = EOS  # lookahead, not an input
    original, a = verify_rows(data, CFG, 8, "same")
    variant, b = verify_rows(data, CFG, 8, "transpose")
    assert a == [27, 31, 32, 32]
    assert b == [28, 32, 32, 30]
    assert original["sha256"] != variant["sha256"] and sum(a) == sum(b) == 122
    ids, _ = layout(CFG, 8, 4, "transpose")
    assert ids[0].tolist() == [32, 36, 40, 44]


@pytest.mark.parametrize("step,count", [(6, 4), (8, 3), (31, 4), (54, 4)])
def test_unmatched_window_is_rejected(step, count):
    with pytest.raises(ValueError):
        layout(CFG, step, count, "same")


def test_allow_exactly_at_boundaries():
    for step in (8, 28, 32, 52):
        _, receipt = layout(CFG, step, 4, "same")
        assert receipt["first"] == step + 1


def test_never_report_second_step_as_first():
    rows = [
        {"train/loss": 2.3 + i, "train/labels": 100 - i, "profile/grad_norm": g}
        for i, g in enumerate([0.5, 1.1, 1.0])
    ]
    summary = observations(rows, "profile/grad_norm")
    assert (summary["first_loss"], summary["first_norm"], summary["valid"]) == (2.3, 0.5, 297)
    assert summary["above_clip"] == 1 and summary["peak"] == 1.1
