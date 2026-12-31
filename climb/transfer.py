"""Reapply the selected H01 supervised and policy settings to a qualifying continuation."""

import argparse
import os
import shlex
import subprocess
import sys

from climb import shortlist, trajectory
from climb.checkpoint import run_dir
from climb.fetch import ROOT, digest
from climb.runtime import write_json
from climb.verify import ensure, read


def stages(decision, winner):
    ensure(
        decision["base"] == trajectory.BASE and winner in trajectory.CHILDREN, "wrong pretraining family"
    )
    rows = {r["name"]: r for r in decision["rows"]}
    calls = []
    for task in ("science", "math"):
        choice = decision["selection"][task]
        line = rows[choice]["lineage"].split(" / ")
        ensure(line[-1] == choice and len(set(line)) == len(line), "invalid selected chain")
        parent = winner
        original_parent = trajectory.BASE
        for i, name in enumerate(line, 1):
            row = rows[name]
            allowed = ("science",) if task == "science" else ("math", "rloo")
            ensure(row["method"] in allowed and row["eligible"], "unsupported specialist")
            ensure(row["lineage"].split(" / ") == line[:i], "broken chain")
            target = f"j-{task}-{i}"
            calls.append(
                dict(
                    name=target,
                    parent=parent,
                    method=row["method"],
                    original=name,
                    original_parent=original_parent,
                    task=task,
                )
            )
            parent, original_parent = target, name
    return calls


def options(stage, cfg):
    method = stage["method"]
    ensure(cfg["method"] == method and cfg["initial"]["source"] == stage["original_parent"], "wrong source")
    flags = ["lr", "pools", "seed", "batch_tokens"]
    switches = ["route_kernel"]
    if method == "rloo":
        module = "climb.policy"
        flags.extend(["cache", "count", "width", "draws", "limit"])
        if cfg.get("epochs", 1) != 1:
            flags.append("epochs")
        if "minimum" in cfg:
            flags.append("minimum")
    else:
        ensure(method in ("science", "math"), "unsupported method")
        module = "climb.fit"
        flags.extend(["method", "epochs", "positive_weight"])
        if "retain_kl" in cfg:
            flags.append("retain_kl")
        if "save_every" in cfg:
            flags.append("save_every")
        switches.extend(["loss_kernel", "flat_fit", "replay_graph"])
    args = ["-m", module, "--name", stage["name"], "--source", stage["parent"]]
    if "order_sha256" in cfg:
        args.append("--record-order")
    for field in flags:
        args.extend(["--" + field.replace("_", "-"), str(cfg[field])])
    for field in switches:
        if cfg.get(field):
            args.append("--" + field.replace("_", "-"))
    return args


def signature(cfg, parent):
    """Only the starting weights, their identity, and the code revision can change."""
    config = cfg.copy()
    origin = config.pop("initial")
    ensure(origin["source"] == parent, "mismatched ancestry")
    if config.get("retain_kl"):
        ensure(config.pop("reference") == origin["sha256"], "retention anchor")
    config.pop("commit", None)
    return config


def plan():
    record = read(trajectory.DEST)
    ensure(record["continuations"], "both continuation scores required")
    ranking = trajectory.select(record["points"][4], record["points"][5:])
    ensure(ranking == record["selection"] and ranking["winner"], "no qualifying continuation")
    base = trajectory.BASE
    source = ROOT / "audit" / "shortlist" / f"{base}.json"
    decision = read(source)
    ensure(decision == shortlist.study(base), "H01 shortlist changed")
    return stages(decision, ranking["winner"])


def config(name):
    return read(run_dir(name) / "run.json")["config"]


def check(calls):
    winner = calls[0]["parent"]
    decision = shortlist.study(winner)
    ensure(
        {r["name"] for r in decision["rows"]} == {r["name"] for r in calls}, "different continuation fits"
    )
    for call in calls:
        before = config(call["original"])
        after = config(call["name"])
        ensure(
            signature(before, call["original_parent"]) == signature(after, call["parent"]),
            f"settings changed for {call['name']}",
        )
        call["before"] = digest(run_dir(call["original"]) / "run.json")
        call["after"] = digest(run_dir(call["name"]) / "run.json")
    write_json(
        ROOT / "audit" / "transfer.json", dict(source=trajectory.BASE, destination=winner, stages=calls)
    )
    print("matched settings", winner, len(calls))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--run", help="One stage from the printed plan")
    group.add_argument("--check", action="store_true")
    args = ap.parse_args()
    tasks = plan()
    if args.check:
        check(tasks)
    elif args.run:
        current = next((s for s in tasks if s["name"] == args.run), None)
        ensure(current is not None, "unknown stage")
        command = options(current, config(current["original"]))
        subprocess.run(
            [sys.executable, *command],
            env=dict(os.environ, PYTORCH_ALLOC_CONF="expandable_segments:True"),
            check=True,
        )
    else:
        for stage in tasks:
            print(stage["original"], "to", stage["name"])
            print(
                "PYTORCH_ALLOC_CONF=expandable_segments:True",
                shlex.join(["python", *options(stage, config(stage["original"]))]),
            )
