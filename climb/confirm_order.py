"""Estimate how the effect of rearranging batches changed with five-block residuals."""

import numpy as np

from climb.confirm_rates import REPS, SEED, choices, verify_cell
from climb.fetch import ROOT
from climb.rates import study
from climb.report import journal
from climb.row_order import plan
from climb.row_study import BASE, RECEIPT, VARIANT, gradient_summary
from climb.runtime import write_json
from climb.verify import ensure, read

NAMES = (BASE, VARIANT, "g09-routed-73m-500m", "l01-rows-routed-73m-500m")
EFFECTS = {
    "ordinary_order": (-1, 1, 0, 0),
    "five_block_order": (0, 0, -1, 1),
    "original_residual": (-1, 0, 1, 0),
    "spread_residual": (0, -1, 0, 1),
    "interaction": (1, -1, -1, 1),
}


def shared(index, run, training, source):
    """Remove only the documented differences, then compare everything else."""
    info, cfg = dict(run), dict(training)
    routed = index >= 2
    expected = source["order"] if index % 2 else None
    ensure(info.pop("row_order", None) == expected, "sequence order")
    ensure(info.pop("attn_res_blocks") == cfg.pop("attn_res_blocks") == 5 * routed, "architecture")
    ensure(info.pop("parameters") == 72_903_699 + 41_984 * routed, "model size")
    for key in ("route_kernel", "pack_projections"):
        ensure(info.pop(key, False) is routed, "execution path")
    ensure(info["data_hash"] == source["sha256"], "training stream")
    return info, cfg


def check_counts(labels, starts, side, total):
    """Match step counts within each order and totals within each transposed square."""
    counts = np.asarray(labels)
    ensure(counts.ndim == 2 and len(counts) == 4 and (counts > 0).all(), "expected four label series")
    ensure(np.array_equal(counts[:2], counts[2:]), "different counts between architectures")
    ensure((counts.sum(axis=1) == total).all(), "total supervised predictions")
    changed = np.zeros(counts.shape[1], dtype=bool)
    for first in starts:
        left = first - 1
        right = left + side
        ensure(left >= 0 and right <= len(changed) and not changed[left:right].any(), "invalid square")
        group = counts[:2, left:right].sum(axis=1)
        ensure(group[0] == group[1], "label count changed within a square")
        changed[left:right] = True
    ensure((counts[0, ~changed] == counts[1, ~changed]).all(), "labels changed outside squares")
    return changed


def analyze():
    source = read(RECEIPT)
    order = source["order"]
    items, labels, norms = [], [], []
    for i, name in enumerate(NAMES):
        folder = ROOT / "runs" / name
        run = read(folder / "run.json")["config"]
        cfg = read(folder / "training.json")["config"]
        ensure(order == plan(cfg)[1], "different order fingerprint")
        current = shared(i, run, cfg, source)
        if not i:
            baseline = current
        ensure(current == baseline, "unmatched configuration")
        item = verify_cell(i, name, source["sha256"], (0.0048, 0.0024), fixed_rates=True)
        rows = journal(folder)
        schedule = [(r["optim/lr"], r["optim/muon_lr"], r["progress/tokens"]) for r in rows]
        if not i:
            control = schedule
        ensure(schedule == control, "unequal learning rates or positions")
        labels.append([r["train/labels"] for r in rows])
        norms.append([r["optim/grad_norm"] for r in rows])
        items.append(item)
    changed = check_counts(labels, order["first_steps"], order["side"], source["labels"])
    ensure(changed.sum() == source["changed"] == 3264, "number of changed steps")
    ensure(len({r[3] for r in items}) == 1, "incompatible evaluators")
    for values, (arm, *_) in zip(norms, items, strict=True):
        arm["rearranged_steps"] = gradient_summary(np.asarray(values)[changed])
    text = study([r[1] for r in items], seed=SEED, reps=REPS, effects=EFFECTS)
    accuracy = choices([r[2] for r in items], seed=SEED + 1, effects=EFFECTS)
    effects = {k: {**text[k], **accuracy[k]} for k in EFFECTS}
    for key, result in effects.items():
        print(key, result["mean"], result["science"])
    write_json(
        ROOT / "audit" / "order-confirmation.json",
        dict(
            arms=[r[0] for r in items],
            data_hash=source["sha256"],
            order=order,
            labels=source["labels"],
            text_seed=SEED,
            choice_seed=SEED + 1,
            reps=REPS,
            effects=effects,
        ),
    )


if __name__ == "__main__":
    analyze()
