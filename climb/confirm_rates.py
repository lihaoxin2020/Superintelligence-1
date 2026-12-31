"""Paired changes in the full 500M study with two choices of rates and residuals."""

import numpy as np

from climb.choices import HEADLINE, SCIENCE
from climb.fetch import ROOT, digest
from climb.paired import interval, windows
from climb.rates import study
from climb.report import journal
from climb.runtime import DEV, write_json
from climb.verify import ensure, read

NAMES = ("b01-token-73m-500m", "g08-rates-73m-500m", "d01-attnres-73m-500m", "g09-routed-73m-500m")
CONTRASTS = {
    "ordinary_rate": (-1, 1, 0, 0),
    "five_block_rate": (0, 0, -1, 1),
    "original_residual": (-1, 0, 1, 0),
    "selected_residual": (0, -1, 0, 1),
    "interaction": (1, -1, -1, 1),
}
SEED = 82519
REPS = 10000


def choices(cells, reps=REPS, seed=SEED, *, effects=CONTRASTS):
    ensure(len(cells) == 4, "four models required")
    rng = np.random.default_rng(seed)
    coefficients = np.array(list(effects.values()), dtype=np.int32)
    points, draws = {}, {}
    for task in SCIENCE:
        rows = [x[task] for x in cells]
        keys = [[(r["id"], r["gold"]) for r in group] for group in rows]
        ensure(keys[0] and all(group == keys[0] for group in keys), "unaligned questions or labels")
        y = np.array([[r[HEADLINE[task]] for r in group] for group in rows])
        ensure(np.isin(y, [0, 1]).all(), "binary choices required")
        # Collapse identical four-model outcomes. Resampling those categories is
        # equivalent to drawing the same questions for every contrast.
        outcomes, counts = np.unique(y.T.astype(np.int32), axis=0, return_counts=True)
        n = counts.sum()
        outcomes = outcomes @ coefficients.T
        points[task] = counts @ outcomes / n
        draws[task] = (rng.multinomial(n, counts / n, size=reps) @ outcomes) / n
    points["science"] = np.mean(list(points.values()), axis=0)
    draws["science"] = np.mean(list(draws.values()), axis=0)
    return {k: {t: interval(draws[t][:, i], points[t][i]) for t in points} for i, k in enumerate(effects)}


def verify_cell(index, name, stream, selected, *, fixed_rates=False):
    root = ROOT / "runs" / name
    meta = read(root / "training.json")["config"]
    run = read(root / "run.json")
    info = run["config"]
    final = read(root / "complete.json")
    proof = read(ROOT / "audit" / "runs" / (name + "-online.json"))
    ensure(
        run["id"] == proof["wandb"]["id"] and proof["sha256"] == final["checkpoint_sha256"], "model lineage"
    )
    ensure(
        digest(root / "metrics.jsonl") == proof["metrics"]
        and digest(root / "run.json") == proof["metadata"],
        "training history changed",
    )
    rates = (meta["lr"], meta["muon_lr"])
    routed = index >= 2
    ensure(rates == (selected if fixed_rates or index % 2 else (0.0006, 0.0006)), "rate mismatch")
    ensure(
        info["data_hash"] == stream and info["data_seed"] == info["seed"] == 1337, "data or initialization"
    )
    ensure(
        info["recipe"] == "quota"
        and info["tokens"] == 500_000_000
        and meta["warmup_steps"] == 100
        and meta["cooldown_fraction"] == 0.10
        and meta["grad_clip"] == 1.0,
        "schedule",
    )
    ensure(
        info["parameters"] == 72_903_699 + 41_984 * routed and info["attn_res_blocks"] == 5 * routed,
        "architecture",
    )
    rows = journal(root)
    ensure(len(rows) == proof["wandb"]["matched"] == 3815, "missing training steps")
    ensure(all(r["runtime/micro"] * r["runtime/accumulation"] == 64 for r in rows), "batch size")
    norms = np.asarray([r["optim/grad_norm"] for r in rows])
    ensure((norms > 0).all() and np.isfinite(norms).all(), "invalid gradients")
    dev = name + "-dev"
    eval_proof = read(ROOT / "audit" / "evaluations" / (dev + "-online.json"))
    ensure(eval_proof["suite"] == "dev" and eval_proof["sha256"] == proof["sha256"], "evaluation lineage")
    tasks = {}
    for t in SCIENCE:
        file = ROOT / "runs" / dev / (t + ".json")
        ensure(digest(file) == eval_proof["predictions"][t], "changed predictions")
        tasks[t] = read(file)
    ensure((ROOT / "audit" / ("windows-" + name + ".json")).is_file(), "text audit required first")
    blocks = windows(name)
    score = np.mean([np.mean([r[HEADLINE[t]] for r in tasks[t]]) for t in SCIENCE])
    loss = np.mean([np.sum(np.asarray(blocks[t])[:, 0]) / np.sum(np.asarray(blocks[t])[:, 1]) for t in DEV])
    ensure(abs(loss - proof["mean_loss"]) < 0.001, "block loss mismatch")
    detail = dict(
        name=name,
        url=run["url"],
        checkpoint=proof["sha256"],
        adamw=rates[0],
        muon=rates[1],
        residual_blocks=info["attn_res_blocks"],
        parameters=info["parameters"],
        mean_loss=proof["mean_loss"],
        science=float(score),
        loop_seconds=proof["wall_to_last_log_seconds"],
        training_seconds=proof["train_seconds"],
        warmup_steps=100,
        clipped_warmup=int((norms[:100] > 1).sum()),
        clipped_total=int((norms > 1).sum()),
        clipped_after_500=int((norms[500:] > 1).sum()),
        median_after_500=float(np.median(norms[500:])),
        max_norm=float(norms.max()),
        first_loss=rows[0]["train/loss"],
        max_norm_step=int(norms.argmax() + 1),
        micro=sorted({r["runtime/micro"] for r in rows}),
        route_kernel=bool(info.get("route_kernel")),
        pack_projections=bool(info.get("pack_projections")),
    )
    return detail, blocks, tasks, eval_proof["evaluator"]


def analyze():
    stream = read(ROOT / "audit" / "quota-500000000-1337" / "summary.json")["sha256"]
    screen = read(ROOT / "audit" / "rates.json")
    best = next(row for row in screen["pilots"] if row["name"] == screen["best"])
    rates = (best["adamw"], best["muon"])
    items = [verify_cell(i, name, stream, rates) for i, name in enumerate(NAMES)]
    ensure(len({v[3] for v in items}) == 1, "incompatible evaluators")
    text = study([r[1] for r in items], seed=SEED, reps=REPS, effects=CONTRASTS)
    accuracy = choices([r[2] for r in items], seed=SEED + 1)
    results = {k: {**text[k], **accuracy[k]} for k in CONTRASTS}
    for row, *_ in items:
        print(row)
    for key, entry in results.items():
        print(key, entry["mean"], entry["science"])
    output = dict(
        arms=[r[0] for r in items],
        data_hash=stream,
        pilot=screen["best"],
        text_seed=SEED,
        choice_seed=SEED + 1,
        reps=REPS,
        effects=results,
    )
    write_json(ROOT / "audit" / "rate-confirmation.json", output)


if __name__ == "__main__":
    analyze()
