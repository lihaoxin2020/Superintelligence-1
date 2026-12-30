"""Checks at schedule boundaries, lookahead positions and after restarting mid-block."""

import numpy as np
import pytest
import torch

from climb.pretrain import step_batch
from climb.row_order import independent_counts, matrix, plan, positions, shuffled_batch
from climb.row_study import gradient_summary
from climb.runtime import EOS


def setting(batch, seq, full, tail, switch, warm, cooldown):
    n = full * batch * seq + tail
    return dict(
        total_tokens=n,
        micro_batch_size=batch,
        grad_accum_steps=1,
        max_seq_len=seq,
        warmup_steps=warm,
        phase1_fraction=switch / n,
        cooldown_fraction=cooldown,
    )


def test_real_order_and_boundaries():
    cfg = setting(64, 2048, 3814, 500_000_000 - 3814 * 131072, 350_000_000, 100, 0.10)
    order, record = plan(cfg)
    assert record["sha256"] == "673d339f86d8861d806140660791f78ee0040402ce2837ad923793adf7048757"
    assert record["first_steps"][:2] == [101, 165] and record["first_steps"][-1] == 3312
    assert np.array_equal(order[100], np.arange(100, 164) * 64)
    assert np.array_equal(order[163], np.arange(100, 164) * 64 + 63)
    assert len(record["first_steps"]) == 51
    for i in [0, 99, 2660, 2670, 3375, 3434, 3813, 3814]:
        assert positions(order, i) is None
    for i in [100, 101, 163, 820, 1205, 2659, 2671, 3374]:
        assert np.array_equal(positions(order, i), order[i])
    assert (order.ravel() != np.arange(order.size)).sum() == 205632


@pytest.mark.parametrize("switch", [0, 37, 40, 80, 99, 200, 239, 240, 243])
def test_non_aligned_phases_and_effective_labels(switch):
    cfg = setting(2, 5, 24, 3, switch, 2, 0.2)
    order, meta = plan(cfg)
    t = np.arange(244, dtype="<u2")
    t[5::7] = EOS
    t[-2:] = EOS
    counts = independent_counts(t, cfg, meta)
    original = [step_batch(t, 10 * i, 10, 5, 1, "cpu") for i in range(24)]
    xs, ys = [torch.cat([b[k].view(-1, 5) for b in original]) for k in [0, 1]]
    for idx in range(23, -1, -1):
        sequence = positions(order, idx)
        batch = original[idx] if sequence is None else shuffled_batch(t, sequence, 5, 1, "cpu")
        x, y, n, valid = batch
        assert x.is_contiguous() and y.is_contiguous()
        assert n == 10 and valid == counts[idx]
        assert torch.equal(x.view(-1, 5), xs[order[idx]])
        assert torch.equal(y.view(-1, 5), ys[order[idx]])
    assert int(counts.sum()) == sum(b[3] for b in original)
    with pytest.raises(ValueError, match="changed"):
        independent_counts(t, cfg, {**meta, "sha256": "changed"})


def test_bad_shape_and_no_complete_block():
    with pytest.raises(ValueError, match="schedule"):
        matrix(50, 2, 3, 4, 30, 3)
    with pytest.raises(ValueError, match="squares"):
        plan(setting(4, 1, 6, 0, 11, 1, 0.2))
    with pytest.raises(ValueError, match="constant-rate"):
        plan(setting(4, 1, 60, 0, 11, 1, 0))
    with pytest.raises(ValueError, match="microbatch"):
        shuffled_batch(np.arange(60), [0, 1, 2], 5, 2, "cpu")
    with pytest.raises(ValueError, match="supervised"):
        shuffled_batch(np.full(21, EOS), [0, 1], 5, 2, "cpu")
    assert gradient_summary([1, 0.2, 2])["above_clip"] == 1
    with pytest.raises(ValueError, match="gradient"):
        gradient_summary([1, float("nan")])


def test_trace_follows_the_labels_and_original_fragment():
    from climb.row_study import trace

    group = dict(
        step=3,
        first=2,
        last=4,
        fragment_labels=8,
        peak_labels=4,
        updates=3,
        labels_by_step=[2, 4, 2],
        before_fraction=0.8,
        peak_fraction=0.4,
    )
    rows = [
        {"progress/step": k + 1, "optim/grad_norm": v, "train/labels": 10, "train/loss": 0.6}
        for k, v in enumerate([0.1, 0.2, 3.1, 0.5])
    ]
    left = trace(rows, group, False)
    right = trace(rows, group, True)
    assert [r["document_labels"] for r in left] == [0, 8, 0]
    assert [r["fraction"] for r in right] == [0.2, 0.4, 0.2]
    assert [r["norm"] for r in right] == [0.2, 3.1, 0.5]
    assert [r["step"] for r in right] == [2, 3, 4]
    with pytest.raises(ValueError, match="fragment"):
        trace(rows, dict(group, labels_by_step=[1, 2, 3]), True)
    rows[2]["train/labels"] = 9
    with pytest.raises(ValueError, match="fraction"):
        trace(rows, group, True)
