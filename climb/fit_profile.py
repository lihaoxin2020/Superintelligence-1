"""Paired timings on an identical prefix of two supervised training plans."""

import argparse
import json

import numpy as np

from climb.adapt_data import get_sources
from climb.checkpoint import run_dir
from climb.fetch import ROOT, digest, raw_path
from climb.preferences import PairCorpus
from climb.runtime import write_json
from climb.verify import ensure, read, verify_server
from climb.verify_fit import verify_batches


def load(name, online):
    folder = run_dir(name)
    run = read(folder / "run.json")
    cfg = run["config"]
    start = read(folder / "fit-000000.json")
    ensure(cfg == start["config"] and "profile_steps" in cfg, "expected discarded training prefix")
    ensure(not (folder / "latest.pt").exists(), "unexpected saved state")
    parent = start["cli"]["source"]
    path = (
        raw_path("released") / "model.safetensors"
        if parent == "released"
        else run_dir(parent) / "latest.pt"
    )
    sha = digest(path)
    ensure(cfg["initial"]["sha256"] == sha, "starting weights")
    if cfg["method"] in ("preference", "rejection"):
        sources = {cfg["pools"]: PairCorpus(cfg["pools"], sha)}
        reps = {cfg["pools"]: 1}
    else:
        sources, reps = get_sources(cfg["method"], cfg["pools"])
    ensure(cfg["datasets"] == {k: v.meta for k, v in sources.items()}, "dataset provenance")
    ensure(cfg["repetitions"] == reps, "dataset repetitions")
    rows = list(map(json.loads, (folder / "metrics.jsonl").read_text().splitlines()))
    verify_batches(cfg, rows, sources, reps)
    matched = verify_server(run, rows)["matched"] if online else None
    meta = dict(
        name=name, url=run["url"], server_rows=matched, commit=start["commit"], allocator=start["allocator"]
    )
    return cfg, rows, meta


def paired(a, b, warmup):
    cfg, rows, left = a
    trial, more, right = b
    flags = ("loss_kernel", "route_kernel", "flat_fit", "replay_graph")
    changed = [k for k in flags if cfg.get(k, False) != trial.get(k, False)]
    ensure(changed, "no kernel difference")
    ensure(
        left["allocator"] == right["allocator"] and left["commit"] == right["commit"],
        "execution environment",
    )
    for k in set(cfg) | set(trial):
        if k not in flags:
            ensure(cfg.get(k) == trial.get(k), f"mismatch on {k}")
    ensure(len(rows) == len(more) == cfg["profile_steps"] and 0 < warmup < len(rows), "prefix length")
    for r, s in zip(rows, more, strict=True):
        for k in (
            "progress/step",
            "progress/tokens",
            "progress/labels",
            "train/batch_examples",
            "optim/lr",
        ):
            ensure(r[k] == s[k], f"mismatch on {k}")
    durations = []
    for meta, records, settings in ((left, rows, cfg), (right, more, trial)):
        all_times = np.array([r["speed/step_s"] for r in records], dtype=np.float64)
        ensure(np.isfinite(all_times).all() and (all_times > 0).all(), "invalid step time")
        times = all_times[warmup:]
        durations.append(times)
        n = records[-1]["progress/tokens"] - records[warmup - 1]["progress/tokens"]
        m = records[-1]["progress/labels"] - records[warmup - 1]["progress/labels"]
        meta.update(
            first_seconds=float(all_times[0]),
            warmup_seconds=float(all_times[:warmup].sum()),
            timed_seconds=float(times.sum()),
            total_seconds=float(all_times.sum()),
            aggregate_tps=float(n / times.sum()),
            median_step_s=float(np.median(times)),
            labels_per_s=float(m / times.sum()),
            peak_gib=max(r["speed/peak_allocated_gib"] for r in records),
            reserved_gib=max(r["speed/peak_reserved_gib"] for r in records),
            kl_graph_steps=sum(r.get("runtime/kl_graph", 0) for r in records),
            **{k: settings.get(k, False) for k in flags},
        )
    loss = np.array([abs(x["train/loss"] - y["train/loss"]) for x, y in zip(rows, more, strict=True)])
    grads = np.array(
        [abs(y["optim/grad_norm"] / x["optim/grad_norm"] - 1) for x, y in zip(rows, more, strict=True)]
    )
    # Estimate only when steady savings can offset an initial timing penalty.
    saving = (left["timed_seconds"] - right["timed_seconds"]) / len(durations[0])
    penalty = right["warmup_seconds"] - left["warmup_seconds"]
    return dict(
        saved_per_step=saving,
        warmup_penalty=penalty,
        estimated_break_even=warmup + penalty / saving if saving > 0 and penalty > 0 else None,
        parent=cfg["initial"]["source"],
        checkpoint=cfg["initial"]["sha256"],
        method=cfg["method"],
        positions=n,
        labels=m,
        changed=changed,
        reference=left,
        candidate=right,
        warmup=warmup,
        measure=len(rows) - warmup,
        speedup=right["aggregate_tps"] / left["aggregate_tps"] - 1,
        faster_steps=int(np.count_nonzero(durations[0] > durations[1])),
        first_loss_gap=float(loss[0]),
        max_loss_gap=float(loss.max()),
        first_relative_norm_gap=float(grads[0]),
        max_relative_norm_gap=float(grads.max()),
        max_kl_gap=max(
            abs(r.get("train/replay_kl", 0) - s.get("train/replay_kl", 0))
            for r, s in zip(rows, more, strict=True)
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reference")
    ap.add_argument("candidate")
    ap.add_argument("--warmup", type=int, default=6)
    ap.add_argument("--online", action="store_true")
    args = ap.parse_args()
    result = paired(load(args.reference, args.online), load(args.candidate, args.online), args.warmup)
    dest = ROOT / "audit" / "fit_profiles"
    dest.mkdir(parents=True, exist_ok=True)
    suffix = "-online" if args.online else ""
    write_json(dest / f"{args.candidate}-vs-{args.reference}{suffix}.json", result)
    print(json.dumps(result, indent=2))
