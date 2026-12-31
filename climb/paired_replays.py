"""Compare two replays of identical optimizer updates, including warmup drift."""

import argparse
import json
import math
from urllib.parse import urlsplit

import numpy as np

from climb.checkpoint import run_dir
from climb.compare_replay import summarize
from climb.fetch import ROOT
from climb.runtime import write_json
from climb.verify import ensure, read

MATCH = ("checkpoint", "data_hash", "gpu", "step", "cursor", "tokens_per_update", "warmup", "measure")
OPTIONS = dict(
    micro=None,
    accumulation=None,
    graph_muon=False,
    dynamic_muon=False,
    varlen_capacity=None,
    route_kernel=False,
    pack_projections=False,
    loss_kernel=False,
    activation_budget=None,
    recompute_mlp=False,
)
HISTORY = (
    "progress/tokens",
    "profile/step",
    "profile/warmup",
    "profile/loss",
    "profile/grad_norm",
    "profile/step_s",
    "profile/peak_gib",
    "profile/reserved_gib",
)


def validate(cfg, rows):
    span = cfg["tokens_per_update"]
    w = cfg["warmup"]
    ensure(w >= 0 and cfg["measure"] > 0 and len(rows) == w + cfg["measure"], "incomplete replay")
    ensure(cfg["cursor"] == cfg["step"] * span, "snapshot cursor")
    ensure(cfg["micro"] * cfg["accumulation"] * 2048 == span, "wrong effective batch")
    for i, row in enumerate(rows, 1):
        ensure(row["profile/step"] == cfg["step"] + i, "step mismatch")
        ensure(row["progress/tokens"] == cfg["cursor"] + span * i, "cursor mismatch")
        ensure(row["profile/warmup"] == int(i <= w), "warmup mismatch")
        for k in HISTORY[3:]:
            ensure(math.isfinite(row[k]) and row[k] > 0, f"invalid {k}")
    ensure([r["profile/loss"] for r in rows] == cfg["losses"], "loss record mismatch")
    times = [r["profile/step_s"] for r in rows[w:]]
    ensure(times == cfg["seconds"], "time record mismatch")
    stats = summarize(times, span)
    for key in ("median_tps", "aggregate_tps"):
        ensure(math.isclose(stats[key], cfg["result/" + key]), f"{key} mismatch")
    stats.update(
        peak_gib=rows[-1]["profile/peak_gib"],
        reserved_gib=rows[-1]["profile/reserved_gib"],
        commit=cfg["commit"],
        **{k: cfg.get(k, v) for k, v in OPTIONS.items()},
    )
    return stats


def paired(left, right, a, b):
    for k in MATCH:
        ensure(left[k] == right[k], f"different {k}")
    base = validate(left, a)
    trial = validate(right, b)
    changed = [k for k in OPTIONS if base[k] != trial[k]]
    gap = np.abs(np.asarray(left["losses"]) - np.asarray(right["losses"]))
    norms = np.array([[r["profile/grad_norm"] for r in rows] for rows in (a, b)])
    relative = np.abs(norms[1] / norms[0] - 1)
    lead = np.array(left["seconds"]) > np.array(right["seconds"])
    return dict(
        **{k: left[k] for k in MATCH},
        changed=changed,
        reference=base,
        candidate=trial,
        speedup=trial["aggregate_tps"] / base["aggregate_tps"] - 1,
        median_speedup=trial["median_tps"] / base["median_tps"] - 1,
        faster_steps=int(lead.sum()),
        first_loss_gap=float(gap[0]),
        max_loss_gap=float(gap.max()),
        first_relative_norm_gap=float(relative[0]),
        median_relative_norm_gap=float(np.median(relative)),
        max_relative_norm_gap=float(relative.max()),
    )


def verify_server(api, run, rows, stats):
    parts = urlsplit(run["url"]).path.rstrip("/").split("/")
    ensure(parts[-2:] == ["runs", run["id"]], "run ID mismatch")
    remote = api.run("/".join([*parts[-4:-2], run["id"]]))
    ensure(remote.state == "finished", f"server state {remote.state}")
    history = list(remote.scan_history(keys=list(HISTORY)))
    ensure(len(history) == len(rows), f"server returned {len(history)} of {len(rows)} rows")
    for i, (a, b) in enumerate(zip(rows, history, strict=True), 1):
        for k in HISTORY:
            ok = a[k] == b[k] if k in HISTORY[:3] else math.isclose(a[k], b[k], rel_tol=1e-6)
            ensure(ok, f"server mismatch at step {i} for {k}")
    for k in ("result/aggregate_tps", "result/median_tps", "profile/peak_gib"):
        ensure(math.isclose(remote.summary[k], stats[k], rel_tol=1e-6), f"summary mismatch for {k}")
    return len(history)


def compare(reference, candidate, online=False):
    if online:
        import wandb

        api = wandb.Api(timeout=45)
    inputs, meta = [], []
    for name in (reference, candidate):
        folder = run_dir(name)
        run = read(folder / "run.json")
        cfg = read(folder / "complete.json")
        ensure(all(cfg[k] == v for k, v in run["config"].items()), "configuration mismatch")
        rows = list(map(json.loads, (folder / "metrics.jsonl").read_text().splitlines()))
        server_rows = verify_server(api, run, rows, cfg) if online else None
        inputs.append((cfg, rows))
        meta.append(dict(name=name, url=run["url"], id=run["id"], server_rows=server_rows))
    result = paired(inputs[0][0], inputs[1][0], inputs[0][1], inputs[1][1])
    for k, entry in zip(("reference", "candidate"), meta, strict=True):
        result[k].update(entry)
    dest = ROOT / "audit" / "paired_replays"
    dest.mkdir(parents=True, exist_ok=True)
    suffix = "-online" if online else ""
    write_json(dest / f"{candidate}-vs-{reference}{suffix}.json", result)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("--online", action="store_true")
    args = parser.parse_args()
    compare(args.reference, args.candidate, args.online)
