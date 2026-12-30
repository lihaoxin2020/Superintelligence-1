"""Analyze the four matched optimizer pilots and optional boundary points."""

import argparse

import numpy as np

from climb.checkpoint import run_dir
from climb.fetch import ROOT
from climb.paired import interval, windows
from climb.report import journal, read
from climb.runtime import DEV, write_json
from climb.verify import ensure

# Order is AdamW low/high crossed with Muon low/high. Keep extra pilots out of these contrasts.
GRID = ((0.0006, 0.0006), (0.0012, 0.0006), (0.0006, 0.0024), (0.0012, 0.0024))
EFFECTS = {
    "adamw": (-0.5, 0.5, -0.5, 0.5),
    "muon": (-0.5, -0.5, 0.5, 0.5),
    "interaction": (1, -1, -1, 1),
    "both_vs_low": (-1, 0, 0, 1),
}
STEPS = (250, 500, 750, 954)


def study(blocks, seed=6281, reps=10000, *, effects=EFFECTS):
    """Sample each text block once per draw for all four models, weighted by valid labels."""
    ensure(len(blocks) == 4, "expected four matched cells")
    rng = np.random.default_rng(seed)
    coefficients = np.asarray(list(effects.values()))
    points, samples = {}, {}
    for domain in DEV:
        scores = np.asarray([x[domain] for x in blocks], dtype=np.float64)
        ensure(scores.ndim == 3 and scores.shape[-1] == 2 and scores.shape[1] > 0, "invalid scores")
        ensure(np.isfinite(scores).all() and (scores[:, :, 1] > 0).all(), "invalid loss or labels")
        labels = scores[0, :, 1]
        ensure((scores[:, :, 1] == labels).all(), "different labels")
        delta = coefficients @ scores[:, :, 0]
        points[domain] = delta.sum(axis=1) / labels.sum()
        n = len(labels)
        draws = rng.multinomial(n, [1 / n] * n, size=reps)
        samples[domain] = (draws @ delta.T) / (draws @ labels)[:, None]
    points["mean"] = np.mean(list(points.values()), axis=0)
    samples["mean"] = np.mean(list(samples.values()), axis=0)
    return {k: {d: interval(samples[d][:, i], points[d][i]) for d in points} for i, k in enumerate(effects)}


def gradients(values, clip):
    """Report norms before clipping, separating warmup and the last half of the pilot."""
    v = np.asarray(values)
    ensure(v.shape == (954,) and np.isfinite(v).all() and (v > 0).all(), "invalid gradient norms")
    return dict(
        threshold=clip,
        norm_median=float(np.median(v)),
        norm_p99=float(np.quantile(v, 0.99)),
        norm_max=float(v.max()),
        max_step=int(v.argmax() + 1),
        above_threshold=int((v > clip).sum()),
        above_after_warmup=int((v[100:] > clip).sum()),
        above_after_500=int((v[500:] > clip).sum()),
        median_after_500=float(np.median(v[500:])),
    )


def pilot(name):
    path = run_dir(name)
    receipt = read(ROOT / "audit" / "runs" / f"{name}-online.json")
    card = read(path / "run.json")
    cfg = card["config"]
    meta = read(path / "training.json")
    final = read(path / "complete.json")
    rows = journal(path)
    ensure(
        receipt["wandb"]["id"] == card["id"]
        and receipt["wandb"]["matched"] == len(rows) == 954
        and receipt["sha256"] == final["checkpoint_sha256"],
        "unverified training history",
    )
    ensure(
        cfg["data_hash"]
        == final["sha256_data"]
        == read(ROOT / "audit" / f"{cfg['recipe']}-125000000-1337" / "summary.json")["sha256"],
        "pilot input stream",
    )
    rate = (cfg["lr"], cfg["muon_lr"])
    targets = dict(
        tokens=125_000_000,
        steps=954,
        warmup=100,
        micro=16,
        accumulation=4,
        cooldown=0.2,
        seed=1337,
        data_seed=1337,
        parameters=72_903_699,
        attn_res_blocks=0,
        dynamic_muon=True,
        pack_projections=True,
        compile=True,
    )
    ensure(all(cfg.get(k) == v for k, v in targets.items()), "incorrect screen configuration")
    fixed = {k: v for k, v in cfg.items() if k not in ("lr", "muon_lr")}
    fixed["training"] = {k: v for k, v in meta["config"].items() if k not in ("lr", "min_lr", "muon_lr")}
    ensure([r["progress/step"] for r in rows if "val/mean_loss" in r] == list(STEPS), "validation steps")
    ensure(rows[-1]["val/mean_loss"] == receipt["mean_loss"], "final score mismatch")
    details = dict(
        name=name,
        checkpoint=receipt["sha256"],
        adamw=rate[0],
        muon=rate[1],
        url=card["url"],
        **gradients([r["optim/grad_norm"] for r in rows], meta["config"]["grad_clip"]),
        **{f"mean_{i}": rows[i - 1]["val/mean_loss"] for i in STEPS},
        **{d: rows[-1][f"val/{d}_loss"] for d in DEV},
    )
    return rate, fixed, details


def analyze(names):
    cells = {}
    fixed = None
    for name in names:
        rate, cfg, item = pilot(name)
        ensure(rate not in cells, "duplicate rate pair")
        ensure(fixed is None or cfg == fixed, "unmatched pilot settings")
        cells[rate] = item
        fixed = cfg
    ensure(set(GRID) <= cells.keys(), "screen is incomplete")
    blocks = [windows(cells[k]["name"]) for k in GRID]
    effects = study(blocks)
    for rate, block in zip(GRID, blocks):
        for d in DEV:
            nll, size = np.asarray(block[d]).sum(axis=0)
            ensure(abs(nll / size - cells[rate][d]) <= 1e-4, "final text score changed")
    best = min(cells.values(), key=lambda c: c["mean_954"])
    return dict(
        recipe=fixed["recipe"],
        data_hash=fixed["data_hash"],
        seed=fixed["seed"],
        best=best["name"],
        pilots=list(cells.values()),
        effects=effects,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("models", nargs="+")
    output = analyze(ap.parse_args().models)
    write_json(ROOT / "audit" / "rates.json", output)
    for row in output["pilots"]:
        print(row["name"], row["mean_954"], row["above_threshold"], row["above_after_500"])
    for key, values in output["effects"].items():
        print(key, values["mean"])
    print("Lowest final mean", output["best"])
