"""Check W&B diagnostics, frozen-window provenance and matched pre-switch comparisons."""

import argparse
import json
import math

import numpy as np
import torch

from climb.checkpoint import run_dir
from climb.fetch import ROOT, digest
from climb.paired import interval, paired_nll
from climb.runtime import DEV, EOS, dev_ids, write_json
from climb.shift import LENGTH, SEQUENCES, sample_offsets, summarize
from climb.verify import ensure, read
from climb.verify_eval import check_remote

OUT = ROOT / "audit" / "probes"
BLOCK = LENGTH * SEQUENCES


def frozen(data, cfg, stream):
    offsets = sample_offsets(cfg["boundary"], cfg["cursor"], len(stream) - 1)
    ensure(data["offsets"] == [v.tolist() for v in offsets], "mismatched windows")
    ensure(cfg["positions_per_phase"] == len(offsets[0]) * BLOCK, "sample size")
    blocks = np.asarray(data["blocks"], dtype=np.float64)
    ensure(blocks.shape == (2, len(offsets[0]), 2), "missing block")
    for samples, starts in zip(blocks, offsets, strict=True):
        labels = [np.count_nonzero(stream[i : i + BLOCK] != EOS) for i in starts]
        ensure(np.array_equal(samples[:, 1], labels), "label count mismatch")
        ensure(np.isfinite(samples).all() and (samples > 0).all(), "invalid loss or labels")
    metrics = summarize(blocks)
    ensure(data["metrics"] == metrics, "shift summary mismatch")
    return metrics


def intervention(data, cfg, parent):
    ensure(cfg["holdouts"] == dev_ids(), "holdout mismatch")
    ensure(all(data[k] == v for k, v in cfg.items()), "changed configuration")
    if "calibration" in cfg:
        calibration = cfg["calibration"]
        ensure(parent["sha256_data"] == calibration["stream"], "incorrect calibration data")
        rng = np.random.default_rng(calibration["seed"])
        starts = rng.integers(0, parent["progress/tokens"] - 2048 + 1, size=8)
        ensure(starts.tolist() == calibration["starts"], "calibration starts")
        ensure(set(cfg["modes"]) == {"uniform", "fixed"} and data["statistics"], "missing statistics")
        for row in data["statistics"].values():
            weights = np.asarray(row["mean"])
            ensure((weights >= 0).all() and np.isclose(weights.sum(), 1, atol=1e-5), "invalid mean weights")
    else:
        ensure(cfg["modes"] == ["no_lookup"] and not data["statistics"], "unexpected modes")
    ensure(set(cfg["modes"]) == data["results"].keys(), "incomplete intervention")
    metrics = {}
    for mode, values in data["results"].items():
        for key in (*DEV, "mean"):
            result = values[key]
            ensure(
                math.isclose(result["reference"], parent[f"val/{key}_loss"], abs_tol=1e-4),
                "different original loss",
            )
            ensure(
                math.isclose(result["candidate"] - result["reference"], result["delta"], abs_tol=1e-8),
                "incorrect loss difference",
            )
            metrics[f"{mode}/{key}_delta"] = result["delta"]
        mean = sum(metrics[f"{mode}/{key}_delta"] for key in DEV) / len(DEV)
        ensure(math.isclose(mean, metrics[f"{mode}/mean_delta"], abs_tol=1e-8), "incorrect mean")
    if "exposure" in cfg:
        from climb.pair_usage import check_totals, exposure_files

        setup, _ = exposure_files()
        ensure(setup["groups_sha256"] == cfg["exposure"]["groups"], "group digest")
        ensure(parent["sha256_data"] == setup["sha256"] == cfg["exposure"]["stream"], "exposure stream")
        check_totals(data["results"]["no_lookup"], data["by_exposure"])
        for domain, groups in data["by_exposure"].items():
            ensure(
                {k: v["labels"] for k, v in groups.items()} == setup["development"][domain],
                "exposure sizes",
            )
            metrics.update({f"exposure/{domain}_{k}": v["delta"] for k, v in groups.items()})
    return metrics


def compare(a, b, reps=10000):
    """Use matching 16,384-token blocks within each phase and independent draws across phases."""
    for key in ("cursor", "boundary", "data_hash", "positions_per_phase"):
        ensure(a["setup"][key] == b["setup"][key], f"different {key}")
    ensure(a["record"]["offsets"] == b["record"]["offsets"], "different samples")
    rng = np.random.default_rng(7654)
    phase, draws = {}, []
    for i in range(2):
        phase[f"phase{i+1}"], sample = paired_nll(
            a["record"]["blocks"][i], b["record"]["blocks"][i], rng, reps
        )
        draws.append(sample)
    change = interval(draws[1] - draws[0], phase["phase2"]["delta"] - phase["phase1"]["delta"])
    return dict(
        reference=a["name"],
        candidate=b["name"],
        results=phase,
        change_in_gap=change,
        reps=reps,
        seed=7654,
        stream=a["setup"]["data_hash"],
    )


def audit(name, online=False):
    folder = run_dir(name)
    run = read(folder / "run.json")
    cfg = run["config"]
    data = read(folder / "complete.json")
    is_shift = name.endswith("-shift")
    ensure(is_shift or name.endswith("-pathways"), "unrecognized diagnostic")
    ref = cfg["model" if is_shift else "source"]
    snapshot = run_dir(ref["source"])
    src = snapshot / "latest.pt"
    ensure(digest(src) == ref["sha256"], "weights changed")
    if is_shift:
        state = torch.load(src, map_location="cpu", weights_only=True, mmap=True)
        ensure(state["tokens_seen"] == cfg["cursor"] and state["step"] == ref["step"], "snapshot cursor")
        dataset = read(snapshot / "training.json")["dataset"]
        path = (
            ROOT
            / "corpus"
            / f"{dataset['recipe']}-{dataset['total_tokens']}-{dataset['seed']}"
            / "train.u16"
        )
        ensure(
            dataset["sha256"] == cfg["data_hash"] == digest(path) == state["metrics"]["sha256_data"],
            "data digest mismatch",
        )
        ensure(dataset["phases"][0]["tokens"] == cfg["boundary"], "boundary mismatch")
        metrics = frozen(data, cfg, np.memmap(path, dtype="<u2", mode="r"))
    else:
        if cfg.get("snapshot"):
            from climb.intervene import snapshot_parent

            parent = snapshot_parent(ref["source"], ref)
            ensure(cfg["tokens"] == parent["progress/tokens"], "snapshot tokens")
        else:
            parent = read(snapshot / "complete.json")
            ensure(parent["checkpoint_sha256"] == ref["sha256"], "source mismatch")
        metrics = intervention(data, cfg, parent)
    history = {}
    for row in map(json.loads, (folder / "metrics.jsonl").read_text().splitlines()):
        row.pop("utc")
        ensure(not history.keys() & row.keys(), "repeated metric")
        history.update(row)
    ensure(history == metrics, "journal mismatch")
    result = dict(name=name, model=ref, metrics=metrics, record_sha256=digest(folder / "complete.json"))
    if online:
        result["wandb"] = check_remote(run, metrics)
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / (name + ("-online" if online else "") + ".json"), result)
    print(name, "verified", len(metrics), "metrics", flush=True)
    return dict(name=name, setup=cfg, record=data)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("names", nargs="+")
    ap.add_argument("--online", action="store_true")
    ap.add_argument("--paired", action="store_true", help="Also compare the two matched shift runs")
    args = ap.parse_args()
    if args.paired and (len(args.names) != 2 or not all(k.endswith("-shift") for k in args.names)):
        ap.error("--paired requires two shift runs")
    results = [audit(k, args.online) for k in args.names]
    if args.paired:
        pair = compare(*results)
        write_json(OUT / f"{args.names[1]}-vs-{args.names[0]}.json", pair)
        print(json.dumps(pair))
