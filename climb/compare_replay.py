"""Compare measured updates from a replay with the original training journal."""

import argparse
import json
import math
import statistics

import numpy as np
import torch

from climb.checkpoint import run_dir
from climb.fetch import ROOT, digest
from climb.runtime import write_json
from climb.verify import ensure, read


def summarize(times, span):
    if not times or any(not math.isfinite(t) or t <= 0 for t in times):
        raise ValueError("invalid timings")
    return dict(
        steps=len(times),
        aggregate_tps=span / statistics.mean(times),
        median_tps=span / statistics.median(times),
        p90_s=float(np.percentile(times, 90)),
    )


def compare_updates(rows, replay, cfg):
    step, warmup, count = cfg["step"], cfg["warmup"], cfg["measure"]
    span = cfg["tokens_per_update"]
    start = cfg["cursor"]
    ensure(start == span * step and count > 0 and warmup >= 0, "invalid reference cursor")
    ensure(len(replay) == len(rows) == warmup + count, "incomplete step range")
    diffs = []
    changes = set()
    for i, (lhs, rhs) in enumerate(zip(rows, replay, strict=True), 1):
        ensure(lhs["progress/step"] == rhs["profile/step"] == step + i, "update mismatch")
        ensure(lhs["progress/tokens"] == rhs["progress/tokens"] == start + i * span, "cursor mismatch")
        ensure(bool(rhs["profile/warmup"]) == (i <= warmup), "warmup mismatch")
        ensure(2048 * lhs["runtime/micro"] * lhs["runtime/accumulation"] == span, "different batch")
        changes.add(lhs["runtime/micro"])
        loss_diff = float(abs(lhs["train/loss"] - rhs["profile/loss"]))
        ensure(math.isfinite(loss_diff), "invalid loss")
        diffs.append(loss_diff)
    ensure(len(changes) == 1, "reference microbatch changed")
    ensure(cfg["micro"] * cfg["accumulation"] * 2048 == span, "different replay batch")
    base = summarize([x["speed/step_s"] for x in rows[warmup:]], span)
    new = summarize([x["profile/step_s"] for x in replay[warmup:]], span)
    base.update(
        micro=changes.pop(),
        captured_steps=sum(r.get("runtime/graph_muon", 0) for r in rows[warmup:]),
        peak_gib=rows[-1]["speed/peak_allocated_gib"],
        reserved_gib=rows[-1]["speed/peak_reserved_gib"],
    )
    new.update(
        micro=cfg["micro"],
        dynamic_muon=cfg.get("dynamic_muon", False),
        graph_muon=cfg.get("graph_muon", False),
        varlen_capacity=cfg.get("varlen_capacity"),
        route_kernel=cfg.get("route_kernel", False),
        pack_projections=cfg.get("pack_projections", False),
        loss_kernel=cfg.get("loss_kernel", False),
        peak_gib=replay[-1]["profile/peak_gib"],
        reserved_gib=replay[-1]["profile/reserved_gib"],
    )
    return dict(
        reference=base,
        replay=new,
        speedup=new["aggregate_tps"] / base["aggregate_tps"] - 1,
        median_speedup=new["median_tps"] / base["median_tps"] - 1,
        max_loss_gap=max(diffs),
        start_step=step + warmup + 1,
        end_step=step + warmup + count,
        measured_tokens=span * count,
    )


def compare(name, replay_name):
    source = run_dir(name)
    trial = run_dir(replay_name)
    cfg = read(trial / "complete.json")
    snapshot = run_dir(cfg["source"])
    setup = read(source / "training.json")
    ensure(setup == read(snapshot / "training.json"), "snapshot is from another experiment")
    ensure(cfg["data_hash"] == setup["dataset"]["sha256"], "data hash mismatch")
    path = snapshot / "latest.pt"
    ensure(cfg["checkpoint"] == digest(path), "snapshot changed")
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    step = cfg["step"]
    ensure(state["step"] == step and state["tokens_seen"] == cfg["cursor"], "wrong snapshot cursor")
    rows = list(map(json.loads, (source / "metrics.jsonl").read_text().splitlines()))
    if step:
        ensure(rows[step - 1]["train/loss"] == state["metrics"]["train/loss"], "wrong starting loss")
    replay = list(map(json.loads, (trial / "metrics.jsonl").read_text().splitlines()))
    results = compare_updates(rows[step : step + len(replay)], replay, cfg)
    ensure(math.isclose(results["replay"]["aggregate_tps"], cfg["result/aggregate_tps"]), "replay speed")
    for key, folder in [("reference", source), ("replay", trial)]:
        results[key].update(name=folder.name, url=read(folder / "run.json")["url"])
    results.update(checkpoint=cfg["checkpoint"], stream=cfg["data_hash"], warmup=cfg["warmup"])
    dest = ROOT / "audit" / "replays"
    dest.mkdir(parents=True, exist_ok=True)
    write_json(dest / (replay_name + ".json"), results)
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("replay")
    args = parser.parse_args()
    compare(args.name, args.replay)
