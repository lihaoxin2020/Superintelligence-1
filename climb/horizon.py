"""Compare the same sequence of full pretraining batches under two cooldown schedules."""

import argparse
import json
import math
import os

import torch

from climb.checkpoint import run_dir
from climb.fetch import ROOT, digest
from climb.paired import compare_blocks, text_blocks
from climb.runtime import DEV, dev_data, dev_ids, evaluate, write_json
from climb.verify import ensure, read, verify_server


def journal(folder):
    return [
        json.loads(s)
        for s in (folder / "metrics.jsonl").read_text().splitlines(keepends=True)
        if s.endswith("\n")
    ]


def inspect_snapshot(folder, parent, step):
    """The saved update must belong to the recorded training stream and journal."""
    saved = torch.load(folder / "latest.pt", weights_only=True, mmap=True, map_location="cpu")
    meta = read(folder / "training.json")
    ensure(meta == read(parent / "training.json"), "different training configuration")
    ensure(
        meta["args"]["name"] == parent.name and meta["run_id"] == read(parent / "run.json")["id"],
        "wrong parent",
    )
    ensure(
        saved["step"] == step > 0 and saved["stage"] == "pretrain" and not saved["complete"],
        "wrong checkpoint step",
    )
    ensure("adam" in saved and "muon" in saved, "optimizer state required")
    row = journal(parent)[step - 1]
    ensure(row["progress/step"] == step and row["progress/tokens"] == saved["tokens_seen"], "wrong cursor")
    ensure(saved["metrics"]["sha256_data"] == meta["dataset"]["sha256"], "wrong stream")
    ensure(all(row.get(k) == v for k, v in saved["metrics"].items() if k != "sha256_data"), "wrong update")
    return digest(folder / "latest.pt")


def pin(name, step):
    parent = run_dir(name)
    target = run_dir(f"prefix-{name}-{step}")
    sha = inspect_snapshot(parent, parent, step)
    target.mkdir()
    # Checkpoints are replaced by atomic rename. The original is never written in place.
    for key in ("latest.pt", "training.json"):
        os.link(parent / key, target / key)
    ensure(inspect_snapshot(target, parent, step) == sha, "checkpoint rotated during copy")
    print(target.name, sha)


def score(folder, model, row, config):
    data = dev_data()
    row.update(evaluate(model, data))
    blocks = text_blocks(model.eval(), data, row)
    write_json(folder / "complete.json", dict(config=config, blocks=blocks, last=row))


def check_updates(rows, original, settings, end):
    """Check cursors and reconstruct the square-root cooldown independently."""
    fraction = settings["cooldown_fraction"]
    count = int(end * fraction)
    stable = end - count
    ensure(stable >= settings["warmup_steps"] and count > 0, "unsupported schedule")
    ensure(len(rows) == len(original) > 0, "missing replay updates")
    first = original[0]["progress/step"]
    ensure(
        settings["warmup_steps"] < first <= stable and first + len(rows) - 1 <= end, "invalid replay span"
    )
    for i, (row, ref) in enumerate(zip(rows, original, strict=True), first):
        ensure(row["progress/step"] == row["profile/step"] == ref["progress/step"] == i, "step")
        for key in ("progress/tokens", "train/labels"):
            ensure(row[key] == ref[key], key)
        ratio = 1 - (1 - settings["min_lr"] / settings["lr"]) * math.sqrt(max(i - stable, 0) / count)
        for key in ("lr", "muon_lr"):
            ensure(math.isclose(row["optim/" + key], settings[key] * ratio, rel_tol=1e-10), key)
        ensure(row["profile/loss"] == row["train/loss"] and math.isfinite(row["train/loss"]), "loss")
    return min(len(rows), stable - first + 1)


def compare(parent_name, control, candidate, online):
    parent = run_dir(parent_name)
    meta = read(parent / "training.json")
    cfg = meta["config"]
    ref = journal(parent)
    histories, blocks, receipts = [], [], []
    shared = None
    span = cfg["micro_batch_size"] * cfg["grad_accum_steps"] * cfg["max_seq_len"]
    full = math.ceil(cfg["total_tokens"] / span)
    for trial, name in enumerate((control, candidate)):
        folder = run_dir(name)
        run = read(folder / "run.json")
        done = read(folder / "complete.json")
        args = run["config"].copy()
        ensure(args == done["config"], "replay configuration mismatch")
        end = args.pop("schedule_steps")
        if shared is None:
            shared = args
        ensure(args == shared, "runs differ beyond the schedule")
        start = args["step"]
        stop = start + args["measure"]
        ensure(args["warmup"] == 0 and stop < full and end == (stop if trial else full), "wrong horizon")
        ensure(args["original_steps"] == full and args["holdouts"] == dev_ids(), "data or schedule")
        ensure(args["tokens_per_update"] == span and args["cursor"] == start * span, "token budget")
        ensure(args["data_hash"] == meta["dataset"]["sha256"], "wrong token file")
        ensure(
            args["checkpoint"] == inspect_snapshot(run_dir(args["source"]), parent, start),
            "initial weights",
        )
        for key in ("micro", "dynamic_muon", "graph_muon", "pack_projections", "route_kernel"):
            ensure(args[key] == meta["args"][key], key)
        ensure(args["varlen_capacity"] is None and not args.get("loss_kernel"), "execution path")
        rows = journal(folder)
        ensure({k: v for k, v in rows[-1].items() if k != "utc"} == done["last"], "final row mismatch")
        stable = check_updates(rows, ref[start:stop], cfg, end)
        ensure(0 < stable < len(rows) if trial else stable == len(rows), "wrong cooldown timing")
        histories.append(rows)
        blocks.append(done["blocks"])
        receipt = verify_server(run, rows) if online else dict(id=run["id"])
        receipt.update(journal=digest(folder / "metrics.jsonl"), results=digest(folder / "complete.json"))
        receipts.append(receipt)
    effects = compare_blocks(*blocks, seed=417, reps=10000)
    original_delta = {}
    for domain in (*DEV, "mean"):
        key = f"val/{domain}_loss"
        for i, field in enumerate(("reference", "candidate")):
            ensure(abs(effects[domain][field] - histories[i][-1][key]) < 1e-4, "different text score")
        original_delta[domain] = histories[0][-1][key] - ref[stop - 1][key]
    gap = max(
        abs(a["train/loss"] - b["train/loss"])
        for a, b in zip(*histories, strict=True)
        if a["progress/step"] <= start + stable
    )
    result = dict(
        parent=parent_name,
        control=control,
        candidate=candidate,
        start=start,
        end=stop,
        span=span,
        stable_updates=stable,
        stable_max_loss_gap=gap,
        control_minus_original=original_delta,
        effects=effects,
        runs=receipts,
    )
    folder = ROOT / "audit" / "cooldown"
    folder.mkdir(parents=True, exist_ok=True)
    tag = "-online" if online else ""
    write_json(folder / f"{candidate}{tag}.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "runs"}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(dest="action", required=True)
    keep = commands.add_parser("pin")
    keep.add_argument("parent")
    keep.add_argument("step", type=int)
    check = commands.add_parser("compare")
    check.add_argument("parent")
    check.add_argument("control")
    check.add_argument("candidate")
    check.add_argument("--online", action="store_true")
    args = ap.parse_args()
    if args.action == "pin":
        pin(args.parent, args.step)
    else:
        compare(args.parent, args.control, args.candidate, args.online)
