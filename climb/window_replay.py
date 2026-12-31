"""Verify fixed-state order controls and a 64-update intervention at the G09 spikes."""
import argparse
import hashlib
import math

import numpy as np

from climb.checkpoint import run_dir
from climb.fetch import ROOT, digest
from climb.horizon import inspect_snapshot, journal, check_updates
from climb.paired import compare_blocks
from climb.pretrain import step_batch
from climb.row_order import settings, shuffled_batch
from climb.row_study import gradient_summary
from climb.runtime import DEV, EOS, dev_ids, write_json
from climb.verify import ensure, read, verify_server

PARENT = "g09-routed-73m-500m"
WINDOWS = (820, 1205)
OUT = ROOT / "audit" / "window-replay"


def layout(cfg, step, size, order):
    total, batch, seq, warm, split, stable = settings(cfg)
    width = batch * seq
    ensure(order in ("same", "transpose") and size == batch, "one complete square required")
    ensure(warm <= step and step + size <= min(total // width, stable), "outside stable schedule")
    ensure(not step * width < split < (step + size) * width, "crosses phase boundary")
    ids = np.arange(step * batch, (step + size) * batch, dtype="<i8").reshape(batch, batch)
    if order == "transpose":
        ids = ids.T.copy()
    return ids, dict(
        order=order, first=step + 1, side=batch, sha256=hashlib.sha256(ids.tobytes()).hexdigest()
    )


def verify_rows(tokens, cfg, step, order):
    """Reconstruct target and lookahead arrays independently of the batch loaders."""
    _, batch, seq, *_ = settings(cfg)
    micro = cfg["micro_batch_size"]
    ids, description = layout(cfg, step, batch, order)
    start = step * batch
    counts = []
    for i, rows in enumerate(ids):
        original = [
            start + (j * batch + i if order == "transpose" else i * batch + j) for j in range(batch)
        ]
        ensure(original == rows.tolist(), "wrong row map")
        offset = (step + i) * batch * seq
        if order == "transpose":
            x, y, n, valid = shuffled_batch(tokens, rows, seq, micro, "cpu")
        else:
            x, y, n, valid = step_batch(tokens, offset, batch * seq, seq, micro, "cpu")
        slabs = np.stack([tokens[r * seq : (r + 1) * seq + 1] for r in original]).astype(np.int64)
        targets = np.where(slabs[:, :-1] == EOS, -100, slabs[:, 1:])
        ensure(
            n == batch * seq and np.array_equal(x.numpy().reshape(batch, seq), slabs[:, :-1]),
            "different inputs",
        )
        ensure(np.array_equal(y.numpy().reshape(batch, seq), targets), "different targets")
        ensure(valid == int((targets != -100).sum()), "different labels")
        counts.append(valid)
    return description, counts


def observations(rows, norm_key):
    return dict(
        **gradient_summary([r[norm_key] for r in rows]),
        first_loss=rows[0]["train/loss"],
        first_norm=rows[0][norm_key],
        valid=sum(r["train/labels"] for r in rows),
    )


def study(step, mode):
    ensure(step in WINDOWS, "unknown window")
    parent = run_dir(PARENT)
    meta = read(parent / "training.json")
    cfg = meta["config"]
    prefix = run_dir(f"snapshot-{PARENT}-{step:04d}")
    sha = inspect_snapshot(prefix, parent, step)
    proof = read(ROOT / "audit" / "runs" / f"{PARENT}-online.json")
    ensure(
        proof["metrics"] == digest(parent / "metrics.jsonl")
        and proof["metadata"] == digest(parent / "run.json"),
        "original journal changed",
    )
    total, batch, seq, *_ = settings(cfg)
    ensure(batch == 64 and cfg["grad_clip"] == 1, "wrong batch or threshold")
    width = batch * seq
    end = math.ceil(total / width)
    original = journal(parent)[step : step + batch]
    data = ROOT / "corpus" / "quota-500000000-1337" / "train.u16"
    data_hash = digest(data)
    ensure(data_hash == meta["dataset"]["sha256"], "different material")
    tokens = np.memmap(data, mode="r", dtype="<u2")
    checks = {order: verify_rows(tokens, cfg, step, order) for order in ("same", "transpose")}
    ensure(checks["same"][1] == [r["train/labels"] for r in original], "different original labels")
    ensure(sum(checks["same"][1]) == sum(checks["transpose"][1]), "labels changed")
    print(step + 1, batch * batch, "rows checked per order", sum(checks["same"][1]), "valid targets")
    if mode == "inputs":
        return
    records = {"original": observations(original, "optim/grad_norm")}
    blocks = {}
    shared = None
    for arm, order in (("first", "same"), ("second", "same"), ("spread", "transpose")):
        folder = run_dir(f"window-{step+1}-{arm}")
        run = read(folder / "run.json")
        saved = read(folder / "complete.json")
        opts = run["config"].copy()
        spec, counts = checks[order]
        ensure(saved["config"] == opts and opts.pop("window") == spec, "order receipt")
        if shared is None:
            shared = opts
        ensure(opts == shared, "additional treatment differences")
        ensure(
            opts["source"] == prefix.name and opts["step"] == step and opts["checkpoint"] == sha, "prefix"
        )
        ensure(opts["holdouts"] == dev_ids() and opts["data_hash"] == data_hash, "streams")
        ensure(
            opts["micro"] == cfg["micro_batch_size"]
            and opts["tokens_per_update"] == width
            and opts["accumulation"] == cfg["grad_accum_steps"]
            and opts["cursor"] == step * width,
            "shape",
        )
        ensure(
            opts["schedule_steps"] == opts["original_steps"] == end
            and opts["measure"] == batch
            and opts["warmup"] == 0,
            "schedule",
        )
        ensure(opts["varlen_capacity"] is None and not opts.get("loss_kernel"), "kernel")
        for key in ("route_kernel", "pack_projections", "graph_muon", "dynamic_muon"):
            ensure(opts[key] == meta["args"][key], key)
        rows = journal(folder)
        expected = [{**r, "train/labels": n} for r, n in zip(original, counts, strict=True)]
        ensure(check_updates(rows, expected, cfg, end) == batch, "different schedule")
        ensure(saved["last"] == {k: v for k, v in rows[-1].items() if k != "utc"}, "final update")
        info = observations(rows, "profile/grad_norm")
        info.update(
            name=folder.name,
            url=run["url"],
            val=rows[-1]["val/mean_loss"],
            journal=digest(folder / "metrics.jsonl"),
            receipt=digest(folder / "complete.json"),
        )
        if mode == "online":
            info["server"] = verify_server(run, rows)
        records[arm] = info
        blocks[arm] = saved["blocks"]
        print(
            step + 1, arm, {k: info[k] for k in ("first_loss", "first_norm", "peak", "above_clip", "val")}
        )
    paired = {}
    for arm in ("second", "spread"):
        effect = compare_blocks(blocks["first"], blocks[arm], 417, 10000)
        for key in (*DEV, "mean"):
            for name, side in (("first", "reference"), (arm, "candidate")):
                score = read(run_dir(records[name]["name"]) / "complete.json")["last"]
                ensure(abs(effect[key][side] - score[f"val/{key}_loss"]) < 1e-4, "block replay")
        paired[arm] = effect
        print(arm, "minus first", effect["mean"])
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(
        OUT / f"{step+1}-{mode}.json",
        dict(
            parent=PARENT, checkpoint=sha, first=step + 1, records=records, paired=paired, inputs=data_hash
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("inputs", "local", "online"))
    ap.add_argument("--step", type=int, choices=WINDOWS)
    args = ap.parse_args()
    for s in WINDOWS if args.step is None else [args.step]:
        study(s, args.mode)
