"""Reconstruct the exact batches and count supervised labels for completed post-training."""

import json
import math

import torch

from climb.adapt_data import get_sources, plan
from climb.checkpoint import run_dir
from climb.fetch import ROOT, digest, raw_path
from climb.fit import learning_rate, order_digest
from climb.preferences import PairCorpus
from climb.replay import Replay
from climb.runtime import write_json
from climb.verify import ensure, read, verify_server


def counts(method, examples):
    if method == "science":
        pairs = [pair for x in examples for pair in x.pairs]
        return sum(len(sequence) - 1 for sequence, _ in pairs), sum(n for _, n in pairs)
    if method == "preference":
        examples = [pair for x in examples for pair in x]
    elif method == "rejection":
        examples = [x[0] for x in examples]
    elif method != "math":
        raise ValueError("unknown fitting method")
    return sum(len(seq) - 1 for seq, _ in examples), sum(len(seq) - prompt for seq, prompt in examples)


def verify_batches(cfg, rows, sources, reps):
    tasks = plan(sources, reps, cfg["epochs"], cfg["batch_tokens"], cfg["seed"])
    if "order_sha256" in cfg:
        ensure(order_digest(tasks) == cfg["order_sha256"], "ordered examples changed")
    steps = cfg["steps"]
    expected = cfg.get("profile_steps", steps)
    ensure(len(rows) == expected and 0 < expected <= steps == len(tasks), "update count")
    tasks = tasks[:expected]
    positions = labels = samples = 0
    for i, ((epoch, group), row) in enumerate(zip(tasks, rows, strict=True), 1):
        n, m = counts(cfg["method"], [sources[k][j] for k, j in group])
        positions += n
        labels += m
        samples += len(group)
        ensure(0 < m <= n <= cfg["batch_tokens"], f"step {i} batch budget")
        ensure(row["train/batch_examples"] == len(group), f"step {i} example count")
        ensure(row["progress/step"] == i and row["progress/epoch"] == epoch + 1, f"step {i} cursor")
        ensure(row["progress/tokens"] == positions and row["progress/labels"] == labels, f"step {i} labels")
        ensure(math.isclose(row["optim/lr"], learning_rate(i, steps, cfg["lr"])), f"step {i} LR")
        if cfg.get("replay_graph"):
            ensure("replay" in cfg and row.get("runtime/kl_graph") in (0, 1), f"step {i} replay graph")
        if "replay" in cfg:
            meta = cfg["replay"]
            ensure(row["progress/replay_positions"] == i * meta["positions"], f"step {i} replay positions")
            ensure(row["progress/replay_targets"] == i * meta["targets"], f"step {i} replay targets")
            kl = row["train/replay_kl"]
            total = row["train/task_loss"] + cfg["retain_kl"] * kl
            ensure(math.isfinite(kl) and kl >= -1e-5, f"step {i} replay KL")
            ensure(math.isclose(total, row["train/loss"], rel_tol=1e-6), f"step {i} joint loss")
        for k in ("train/loss", "optim/grad_norm", "speed/step_s"):
            ensure(math.isfinite(row[k]) and row[k] > 0, f"step {i} {k}")
        ensure(math.isclose(row["speed/step_s"] * row["speed/tokens_per_s"], n), f"step {i} timing")
    return positions, labels, samples


def verify_fit(name, run, remote=False):
    folder = run_dir(name)
    cfg = run["config"]
    ensure("profile_steps" not in cfg, "use climb.fit_profile for discarded prefix runs")
    launch = read(folder / "fit-000000.json")
    parent = launch["cli"]["source"]
    src = (
        raw_path("released") / "model.safetensors"
        if parent == "released"
        else run_dir(parent) / "latest.pt"
    )
    source = digest(src)
    ensure(
        launch["config"] == cfg and cfg["initial"]["sha256"] == source, "parent or configuration changed"
    )
    if cfg["method"] in ("preference", "rejection"):
        sources = {cfg["pools"]: PairCorpus(cfg["pools"], source)}
        reps = {cfg["pools"]: 1}
    else:
        sources, reps = get_sources(cfg["method"], cfg["pools"])
    ensure({k: data.meta for k, data in sources.items()} == cfg["datasets"], "dataset mismatch")
    ensure(cfg["repetitions"] == reps, "repetitions changed")
    rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
    positions, labels, samples = verify_batches(cfg, rows, sources, reps)
    end = read(folder / "complete.json")
    ensure(end["source"] == cfg["initial"], "source mismatch")
    ensure(all(end[k] == v for k, v in rows[-1].items() if k != "utc"), "final receipt")
    ckpt = folder / "latest.pt"
    ensure(digest(ckpt) == end["checkpoint_sha256"], "checkpoint digest")
    state = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)
    ensure(state["complete"] and state["stage"] == cfg["method"], "checkpoint stage")
    ensure(state["step"] == len(rows) and state["tokens_seen"] == positions, "checkpoint cursor")
    ensure(state["label_count"] == labels, "checkpoint labels")
    weights = state["model"].values()
    ensure(all(torch.isfinite(t).all() for t in weights), "nonfinite weights")
    ensure(
        sum({t.data_ptr(): t.numel() for t in weights}.values()) == cfg["parameters"] < 100_000_000, "size"
    )
    result = dict(
        name=name,
        source=parent,
        steps=len(rows),
        examples=samples,
        metadata=digest(folder / "run.json"),
        metrics=digest(folder / "metrics.jsonl"),
        tokens=positions,
        labels=labels,
        sha256=end["checkpoint_sha256"],
        parameters=cfg["parameters"],
        train_seconds=sum(r["speed/step_s"] for r in rows),
    )
    if "replay" in cfg:
        replay = Replay(cfg["seed"])
        ensure(replay.meta == cfg["replay"] and source == cfg["reference"], "replay provenance")
        result.update(
            replay_positions=rows[-1]["progress/replay_positions"],
            replay_targets=rows[-1]["progress/replay_targets"],
            retain_kl=cfg["retain_kl"],
        )
    if remote:
        result["wandb"] = verify_server(run, rows)
    out = ROOT / "audit" / "runs"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / (name + ("-online" if remote else "") + ".json"), result)
    print(json.dumps(result), flush=True)
    return result
