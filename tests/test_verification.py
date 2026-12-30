import numpy as np
import pytest

from climb.verify import DEV, EOS, verify_steps


def example():
    stream = np.array([1, 2, EOS, 3, 4, 5, EOS, EOS], dtype="<u2")
    cfg = dict(
        micro_batch_size=1,
        grad_accum_steps=2,
        max_seq_len=2,
        total_tokens=7,
        lr=0.001,
        min_lr=0.0001,
        warmup_steps=1,
        cooldown_fraction=0.5,
    )
    rows = []
    for i, end in enumerate([4, 7], 1):
        rows.append(
            {
                "progress/step": i,
                "progress/tokens": end,
                "progress/fraction": end / 7,
                "train/labels": 4 - i,
                "train/loss": 10 / i,
                "optim/lr": 0.001 if i == 1 else 0.0001,
                "optim/grad_norm": 0.8,
                "speed/step_s": 1.0,
                "speed/tokens_per_s": 5 - i,
            }
        )
    rows[1].update({"val/mean_loss": 2.0, "runtime/micro": 2, "runtime/accumulation": 1})
    rows[1].update({f"val/{k}_loss": 2.0 for k in DEV})
    return stream, cfg, rows


def test_verify_final_partial_step_and_shape_change():
    stream, cfg, rows = example()
    assert verify_steps(stream, cfg, rows) == 5
    assert verify_steps(stream, cfg, rows[:1], partial=True) == 3
    with pytest.raises(ValueError, match="missing"):
        verify_steps(stream, cfg, rows[:1])


@pytest.mark.parametrize(
    "key",
    ["progress/step", "progress/tokens", "train/labels", "optim/lr", "runtime/micro", "val/mean_loss"],
)
def test_verify_rejects_mismatch(key):
    stream, cfg, rows = example()
    rows[-1][key] += 1
    with pytest.raises(ValueError):
        verify_steps(stream, cfg, rows)


def test_require_muon_curve_when_peak_differs():
    stream, cfg, rows = example()
    cfg["muon_lr"] = cfg["lr"] * 4
    with pytest.raises(ValueError, match="Muon LR"):
        verify_steps(stream, cfg, rows)
    for row in rows:
        row["optim/muon_lr"] = row["optim/lr"] * 4
    assert verify_steps(stream, cfg, rows) == 5
    rows[-1]["optim/muon_lr"] = rows[-1]["optim/lr"]
    with pytest.raises(ValueError, match="Muon LR"):
        verify_steps(stream, cfg, rows)
