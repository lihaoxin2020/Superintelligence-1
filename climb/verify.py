"""Check the real input, effective labels, learning rates and training receipts for each step."""
import argparse
from datetime import datetime
import json
import math
from urllib.parse import urlsplit

import numpy as np
import torch

from climb.checkpoint import run_dir
from climb.fetch import ROOT, digest
from climb.runtime import DEV, EOS, dev_ids, write_json
from climb.telemetry import summarize
from train import _lr_multiplier


def ensure(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(path):
    return json.loads(path.read_text())


def verify_steps(stream, cfg, rows, partial=False, row_order=None):
    batch = cfg["micro_batch_size"] * cfg["grad_accum_steps"]
    span = batch * cfg["max_seq_len"]
    budget = cfg["total_tokens"]
    steps = math.ceil(budget / span)
    ensure(len(stream) == budget + 1 and stream[-2] == EOS, "stream boundary")
    ensure(0 < len(rows) <= steps and (partial or len(rows) == steps), "missing updates")
    shifted = ()
    if row_order is not None:
        from climb.row_order import independent_counts

        shifted = independent_counts(stream, cfg, row_order)
    valid = start = 0
    for step, row in enumerate(rows, 1):
        end = min(budget, start + span)
        ensure(row["progress/step"] == step and row["progress/tokens"] == end, f"step {step} cursor")
        ensure(math.isclose(row["progress/fraction"], end / budget), f"step {step} fraction")
        micro = row.get("runtime/micro", cfg["micro_batch_size"])
        accum = row.get("runtime/accumulation", cfg["grad_accum_steps"])
        ensure(micro * accum == batch, f"step {step} batch")
        n = (
            int(shifted[step - 1])
            if step <= len(shifted)
            else end - start - int(np.count_nonzero(stream[start:end] == EOS))
        )
        ensure(n > 0 and n == row["train/labels"], f"step {step} labels")
        valid += n
        expected = cfg["lr"] * _lr_multiplier(
            step, steps, cfg["warmup_steps"], cfg["min_lr"] / cfg["lr"], cfg["cooldown_fraction"]
        )
        ensure(math.isclose(row["optim/lr"], expected), f"step {step} LR")
        if "optim/muon_lr" in row or cfg.get("muon_lr", cfg["lr"]) != cfg["lr"]:
            expected_muon = cfg["muon_lr"] * (expected / cfg["lr"])
            ensure(math.isclose(row.get("optim/muon_lr", -1.0), expected_muon), f"step {step} Muon LR")
        for key in ["train/loss", "optim/grad_norm", "speed/step_s"]:
            ensure(math.isfinite(row[key]) and row[key] > 0, f"step {step} {key}")
        ensure(
            math.isclose(row["speed/tokens_per_s"] * row["speed/step_s"], end - start), f"step {step} speed"
        )
        if "val/mean_loss" in row or step == steps:
            avg = sum(row[f"val/{k}_loss"] for k in DEV) / len(DEV)
            ensure(math.isclose(row["val/mean_loss"], avg), f"step {step} held-out loss")
        start = end
    return valid


def check_history(history, rows, keys):
    """Match observations by update. Event fields are null between validation passes or writes."""
    expected = [r for r in rows if all(k in r for k in keys)]
    ensure(len(expected) > 0, f"missing history for {keys}")
    observed = []
    for row in history:
        present = [row.get(k) is not None for k in keys if k not in ("progress/step", "progress/tokens")]
        if not any(present):
            continue
        ensure(all(present), "partial W&B observation")
        observed.append(row)
    history = observed
    ensure(len(history) == len(expected), f"W&B has {len(history)} rows, expected {len(expected)}")
    exact = {"progress/step", "progress/tokens", "progress/labels", "train/labels", "train/batch_examples"}
    for local, remote in zip(expected, history, strict=True):
        for key in keys:
            value = remote[key]
            ok = (
                local[key] == value
                if key in exact or isinstance(local[key], int)
                else math.isclose(local[key], value, rel_tol=1e-6)
            )
            ensure(ok, f"W&B mismatch at {local['progress/step']} {key}")
    return len(history)


def history_columns(rows):
    """Check all logged scalars, including validation, saves and instrumentation added on resume."""
    ensure(rows, "empty history")
    sparse = {
        "validation": lambda k: k == "eval/seconds" or k.startswith(("val/", "ppl/")),
        "writes": lambda k: k == "time/checkpoint_s",
        "runtime": lambda k: k.startswith("runtime/"),
    }
    counts = {}
    for row in rows:
        for key in row:
            if key != "utc":
                counts[key] = counts.get(key, 0) + 1
    dense = sorted(k for k, n in counts.items() if n == len(rows))
    required = {"progress/step", "progress/tokens", "train/loss", "optim/lr"}
    ensure(required.issubset(dense), "required columns missing")
    events = {}
    for key in sorted(set(counts) - set(dense)):
        group = next((k for k, match in sparse.items() if match(key)), None)
        ensure(group is not None, f"missing training metric {key}")
        events.setdefault(group, []).append(key)
    for fields in events.values():
        for row in rows:
            ensure(sum(k in row for k in fields) in (0, len(fields)), "partial local event")
    return dense, events


def config_match(expected, actual):
    """W&B may omit empty nested maps. Require all nonempty values and record the omissions."""
    omitted = []

    def visit(local, remote, path):
        if not isinstance(local, dict):
            ensure(local == remote, f"W&B configuration mismatch on {path}")
            return
        ensure(isinstance(remote, dict), f"W&B configuration type on {path}")
        if path:
            ensure(remote.keys() <= local.keys(), f"unexpected W&B configuration under {path}")
        for key, value in local.items():
            field = f"{path}.{key}" if path else key
            if key not in remote and value == {} and path:
                omitted.append(field)
                continue
            ensure(key in remote, f"W&B missing configuration {field}")
            visit(value, remote[key], field)

    visit(expected, actual, "")
    return sorted(omitted)


def verify_server(run, rows):
    import wandb

    parts = urlsplit(run["url"]).path.rstrip("/").split("/")
    ensure(parts[-2:] == ["runs", run["id"]], "run ID mismatch")
    api = wandb.Api(timeout=45)
    online = api.run("/".join([*parts[-4:-2], run["id"]]))
    ensure(online.state == "finished", f"server state {online.state}")
    omitted = config_match(run["config"], online.config)
    keys, checks = history_columns(rows)
    requested = keys + [key for group in checks.values() for key in group]
    history = list(online.scan_history(keys=requested, page_size=500))
    if checks and len(history) < len(rows):
        # Some API versions return only rows that have every requested field.
        history = list(online.scan_history(page_size=500))
    ensure(len(history) == len(rows), f"W&B returned {len(history)} updates, expected {len(rows)}")
    matched = check_history(history, rows, keys)
    ensure(matched == len(rows), "incomplete dense history")
    events = {}
    for name, columns in checks.items():
        event_keys = ["progress/step", "progress/tokens", *columns]
        count = check_history(history, rows, event_keys)
        ensure(count == sum(columns[0] in r for r in rows), "missing local event metric")
        events[name] = dict(keys=event_keys, matched=count)
    final_key = "val/mean_loss" if "val/mean_loss" in rows[-1] else "train/loss"
    ensure(
        math.isclose(online.summary[final_key], rows[-1][final_key], rel_tol=1e-6),
        "W&B summary mismatch",
    )
    device = summarize(online.history(stream="events", samples=10000, pandas=False))
    return dict(
        id=run["id"],
        url=run["url"],
        state=online.state,
        config_keys=sorted(run["config"]),
        omitted_empty_maps=omitted,
        matched=matched,
        keys=keys,
        events=events,
        device=device,
    )


def report(name, remote=False):
    folder = run_dir(name)
    run = read(folder / "run.json")
    info = run["config"]
    if info.get("method") == "rloo":
        from climb.verify_policy import verify_policy

        return verify_policy(name, run, remote)
    if (folder / "fit-000000.json").exists():
        from climb.verify_fit import verify_fit

        return verify_fit(name, run, remote)
    setup = read(folder / "training.json")
    segments = [setup] + [read(p) for p in sorted(folder.glob("restart-*.json"))]
    end = read(folder / "complete.json")
    cfg = setup["config"]
    data = setup["dataset"]
    rows = [json.loads(r) for r in (folder / "metrics.jsonl").read_text().splitlines()]
    ensure(run["id"] == setup["run_id"] and info["holdouts"] == dev_ids(), "wrong run or holdouts")
    ensure(len(rows) == info["steps"], "step count")
    ensure(all(end[k] == v for k, v in rows[-1].items() if k != "utc"), "final receipt")
    fixture = data.get("label") == "unit-test-only" and setup["args"].get("wandb") == "disabled"
    seed = info["data_seed"] if fixture else data["seed"]
    path = ROOT / "corpus" / f"{data['recipe']}-{data['total_tokens']}-{seed}" / "train.u16"
    ensure(digest(path) == data["sha256"] == end["sha256_data"] == info["data_hash"], "data digest")
    stream = np.memmap(path, mode="r", dtype="<u2")
    from climb.continued import initialize

    starter = initialize(setup["args"], cfg, data)
    ensure(starter == info.get("initial") == end.get("source"), "pretraining lineage")
    if starter:
        ensure(info["layout"] == data["layout"] and info["reset_optimizers"], "continuation metadata")
        ensure(
            all(
                seg["args"]["start_from"] == starter["source"] and seg["config"] == cfg for seg in segments
            ),
            "different continuation at restart",
        )
    order = info.get("row_order")
    ensure(
        all(bool(seg["args"].get("transpose_rows")) == (order is not None) for seg in segments),
        "row order changed across segments",
    )
    labels = verify_steps(stream, cfg, rows, row_order=order)
    doc_count = (
        int(np.count_nonzero(stream[:-1] == EOS))
        if fixture
        else sum(sum(p["documents"].values()) for p in data["phases"])
    )
    ensure(labels + doc_count == cfg["total_tokens"], "document count")
    ckpt = folder / "latest.pt"
    ensure(digest(ckpt) == end["checkpoint_sha256"], "checkpoint hash")
    state = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)
    ensure(state["complete"] and state["stage"] == "pretrain", "incomplete checkpoint")
    ensure(state["tokens_seen"] == cfg["total_tokens"] and state["step"] == len(rows), "checkpoint cursor")
    ensure(state["metrics"]["sha256_data"] == data["sha256"], "checkpoint corpus mismatch")
    ensure(state["metrics"]["val/mean_loss"] == end["val/mean_loss"], "checkpoint loss")
    parameters = {}
    for key, tensor in state["model"].items():
        ensure(torch.isfinite(tensor).all(), f"nonfinite checkpoint tensor {key}")
        parameters[tensor.data_ptr()] = tensor.numel()
    ensure(sum(parameters.values()) == info["parameters"] < 100_000_000, "parameter count")
    durations = [r["speed/step_s"] for r in rows]
    wall = (
        datetime.fromisoformat(rows[-1]["utc"]) - datetime.fromisoformat(rows[0]["utc"])
    ).total_seconds() + durations[0]
    result = dict(
        name=name,
        steps=len(rows),
        tokens=state["tokens_seen"],
        labels=labels,
        ignored=doc_count,
        metadata=digest(folder / "run.json"),
        metrics=digest(folder / "metrics.jsonl"),
        parameters=info["parameters"],
        sha256=end["checkpoint_sha256"],
        train_seconds=sum(durations),
        tokens_per_second=state["tokens_seen"] / sum(durations),
        wall_to_last_log_seconds=wall,
        eval_seconds=sum(r.get("eval/seconds", 0) for r in rows),
        checkpoint_seconds=sum(r.get("time/checkpoint_s", 0) for r in rows),
        mean_loss=end["val/mean_loss"],
        segments=[
            dict(
                start=s.get("start_step", 0),
                commit=s["commit"],
                micro=s["config"]["micro_batch_size"],
                accumulation=s["config"]["grad_accum_steps"],
            )
            for s in segments
        ],
    )
    if starter:
        result.update(
            source=starter["source"],
            prior_positions=starter["tokens"],
            lifetime_tokens=starter["tokens"] + state["tokens_seen"],
        )
    if remote:
        result["wandb"] = verify_server(run, rows)
    out = ROOT / "audit" / "runs"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / (name + ("-online" if remote else "") + ".json"), result)
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="+")
    parser.add_argument("--online", action="store_true")
    args = parser.parse_args()
    for name in args.name:
        report(name, args.online)
