"""Regrade the complete local action archive and check the online policy journal."""
import json
import math

import numpy as np
import torch

from climb.checkpoint import run_dir
from climb.fetch import ROOT, SOURCES, digest, raw_path
from climb.fit import learning_rate
from climb.policy_data import FORMAT, batches, grade, question_groups, unpack
from climb.runtime import write_json
from climb.verify import ensure, read, verify_server


def check_steps(cfg, tasks, actions, rows, tok):
    draws = cfg["draws"]
    batch = cfg["width"] * draws
    steps = len(rows)
    ensure(steps == cfg["steps"] == len(tasks) > 0, "wrong number of updates")
    ensure(actions.shape == (steps, batch, cfg["limit"]), "action shape")
    gen = positions = labels = updates = 0
    previous = 0
    for step, (task, log, matrix) in enumerate(zip(tasks, rows, actions, strict=True), 1):
        pairs, stats = grade(task, unpack(matrix), tok, draws, cfg["limit"], minimum=cfg.get("minimum"))
        gen += stats["rollout/generated"]
        positions += stats["train/positions"]
        labels += stats["train/response_tokens"]
        updates += int(bool(pairs))
        expected = {
            "progress/step": step,
            "progress/fraction": step / steps,
            "progress/groups": step * cfg["width"],
            "progress/generated": gen,
            "progress/updates": updates,
            "progress/tokens": positions,
            "progress/labels": labels,
            "optim/lr": learning_rate(step, steps, cfg["lr"]),
            "train/chunks": sum(1 for _ in batches(pairs, cfg["batch_tokens"])),
            **stats,
        }
        for key, value in expected.items():
            ensure(log[key] == value, f"policy step {step} mismatch for {key}")
        ensure(
            all(math.isfinite(value) for key, value in log.items() if key != "utc"), "nonfinite policy log"
        )
        elapsed, rollout, learning = (log[f"speed/{key}_s"] for key in ("step", "rollout", "learning"))
        ensure(
            0 < rollout <= rollout + learning <= elapsed
            and previous + elapsed <= log["time/loop_s"] + 1e-6,
            "invalid policy timer",
        )
        previous = log["time/loop_s"]
        ensure(
            math.isclose(stats["train/positions"] / elapsed, log["speed/tokens_per_s"]),
            "learner throughput",
        )
        ensure(
            math.isclose(stats["rollout/generated"] / rollout, log["speed/generated_per_s"]),
            "sample throughput",
        )
        ensure(log["optim/grad_norm"] >= 0, "invalid norm")
        if not pairs:
            ensure(log["optim/grad_norm"] == log["train/loss"] == 0, "empty group changed weights")
    ensure(updates > 0, "no updates")
    return dict(
        tokens=positions,
        labels=labels,
        generated=gen,
        updates=updates,
        examples=sum(r["train/batch_examples"] for r in rows),
        attempts=steps * batch,
        rewarded=sum(r["rollout/rewarded"] for r in rows),
        mixed=sum(r["rollout/mixed"] for r in rows),
        rollout_seconds=sum(r["speed/rollout_s"] for r in rows),
        train_seconds=sum(r["speed/step_s"] for r in rows),
        loop_seconds=previous,
    )


def verify_policy(name, run, remote=False):
    folder = run_dir(name)
    cfg = run["config"]
    end = read(folder / "complete.json")
    ref = cfg["initial"]
    public = ref["source"] == SOURCES["released"]["repo"]
    parent = "released" if public else ref["source"]
    base = raw_path("released") / "model.safetensors" if public else run_dir(parent) / "latest.pt"
    ensure(ref == end["source"] and digest(base) == ref["sha256"], "parent mismatch")
    ensure(
        cfg["version"] == FORMAT
        and cfg["method"] == "rloo"
        and cfg["cache"] in ("bf16", "fp8")
        and cfg["normalizer"] == cfg["width"] * cfg["draws"] * 128
        and cfg["temperature"] == 1
        and cfg["capacity"] == 512
        and cfg["commit"] == end["commit"],
        "configuration",
    )
    tok, tasks, source = question_groups(
        cfg["pools"], cfg["count"], cfg["width"], cfg["seed"], 512 - cfg["limit"], cfg["epochs"]
    )
    ensure(cfg["steps"] * cfg["width"] == cfg["count"] * cfg["epochs"], "question visits")
    ensure(all(cfg[k] == v for k, v in source.items()), "prompt or corpus changed")
    path = folder / "actions.u16"
    ensure(digest(path) == end["actions"], "changed action archive")
    actions = np.memmap(path, mode="r", dtype="<u2").reshape(-1, cfg["width"] * cfg["draws"], cfg["limit"])
    rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
    totals = check_steps(cfg, tasks, actions, rows, tok)
    model = folder / "latest.pt"
    ensure(digest(model) == end["checkpoint_sha256"], "checkpoint changed")
    state = torch.load(model, map_location="cpu", weights_only=True, mmap=True)
    ensure(
        state["complete"]
        and state["stage"] == "rloo"
        and state["step"] == len(rows)
        and state["tokens_seen"] == totals["tokens"]
        and state["label_count"] == totals["labels"],
        "policy cursor",
    )
    ensure(
        all(end[k] == state["metrics"][k] == v for k, v in rows[-1].items() if k != "utc"), "final receipt"
    )
    weights = state["model"].values()
    ensure(all(torch.isfinite(t).all() for t in weights), "nonfinite policy")
    ensure(
        sum({t.data_ptr(): t.numel() for t in weights}.values()) == cfg["parameters"] < 100_000_000,
        "parameter count",
    )
    receipt = dict(
        name=name,
        source=parent,
        sha256=end["checkpoint_sha256"],
        parameters=cfg["parameters"],
        cache=cfg["cache"],
        actions=end["actions"],
        metrics=digest(folder / "metrics.jsonl"),
        metadata=digest(folder / "run.json"),
        steps=len(rows),
        **totals,
    )
    if remote:
        receipt["wandb"] = verify_server(run, rows)
    directory = ROOT / "audit" / "runs"
    directory.mkdir(exist_ok=True, parents=True)
    write_json(directory / (name + ("-online" if remote else "") + ".json"), receipt)
    print(json.dumps(receipt), flush=True)
    return receipt
