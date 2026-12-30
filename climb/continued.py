"""Load only H01 weights for the paired continuation. Keep the provenance of both stages."""
import math

import torch

from climb.checkpoint import run_dir
from climb.fetch import ROOT, digest
from climb.verify import read, ensure

RECIPES = ("repeat", "fresh")


def schedule(parent, child):
    changed = {"lr", "muon_lr", "min_lr", "cooldown_fraction", "total_tokens"}
    ensure(
        parent.keys() == child.keys() and all(child[k] == v for k, v in parent.items() if k not in changed),
        "different model, optimizer or seed",
    )
    ensure(
        parent["total_tokens"] == 2_500_000_000 and child["total_tokens"] == 500_000_000,
        "continuation budget",
    )
    ensure(child["warmup_steps"] == 100 and child["cooldown_fraction"] == 0.4, "continuation schedule")
    for k in ("lr", "muon_lr"):
        ensure(math.isclose(child[k] * 4, parent[k]), "continuation rate")
    ensure(math.isclose(child["min_lr"] * 10, child["lr"]), "minimum learning rate")


def execution(parent, options):
    keys = ("route_kernel", "pack_projections", "dynamic_muon", "compile")
    ensure(all(bool(parent.get(k)) == bool(options.get(k)) for k in keys), "changed execution path")
    ensure(
        not options.get("transpose_rows") and not options.get("graph_muon"), "changed order or optimizer"
    )


def initialize(options, child, meta, model=None):
    name = options.get("start_from")
    recipe = meta["recipe"]
    ensure((name is not None) == (recipe in RECIPES), "paired continuations require their extended parent")
    if name is None:
        return None
    parent = run_dir(name)
    card = read(parent / "run.json")
    train = read(parent / "training.json")
    final = read(parent / "complete.json")
    proof = read(ROOT / "audit" / "runs" / (name + "-online.json"))
    paired = read(ROOT / "audit" / "continuation" / "verified.json")
    checksum = digest(parent / "latest.pt")
    ensure(
        proof["wandb"]["id"] == card["id"] == train["run_id"]
        and proof["sha256"] == final["checkpoint_sha256"] == checksum,
        "parent weights changed",
    )
    ensure(
        proof["metadata"] == digest(parent / "run.json")
        and proof["metrics"] == digest(parent / "metrics.jsonl"),
        "parent history",
    )
    ensure(
        card["config"]["recipe"] == "extended" and "source" not in final, "not an extended pretraining run"
    )
    ensure(
        final["sha256_data"] == meta["parent"] == paired["parent"] == card["config"]["data_hash"],
        "different parent stream",
    )
    ensure(
        meta["layout"] == paired["layout"]
        and paired["matched_masks"]
        and meta["sha256"] == paired["hashes"][recipe],
        "different matched continuation",
    )
    ensure(
        read(ROOT / "audit" / f"{recipe}-{meta['total_tokens']}-{meta['seed']}" / "summary.json")["sha256"]
        == meta["sha256"],
        "missing stream audit",
    )
    ensure(child["total_tokens"] == meta["total_tokens"], "continuation record")
    schedule(train["config"], child)
    execution(card["config"], options)
    state = torch.load(parent / "latest.pt", weights_only=True, mmap=True, map_location="cpu")
    ensure(
        state["stage"] == "pretrain" and state["complete"] and state["config"] == train["config"],
        "invalid parent state",
    )
    ensure(
        state["step"] == final["progress/step"]
        and state["tokens_seen"] == final["progress/tokens"] == train["config"]["total_tokens"],
        "parent cursor",
    )
    if model is not None:
        model.load_state_dict(state["model"], strict=True)
    return dict(
        source=name,
        sha256=checksum,
        stage="pretrain",
        step=state["step"],
        tokens=state["tokens_seen"],
        parameters=card["config"]["parameters"],
        stream=paired["parent"],
    )
