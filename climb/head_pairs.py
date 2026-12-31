"""Compare the K and N models, holding training positions and total weights fixed."""

import argparse

import torch

from climb.fetch import ROOT
from climb.ledger import entry
from climb.replication import PAIRS, summarize
from climb.report import journal
from climb.runtime import write_json
from climb.seed_pairs import SEEDS, load_pair
from climb.verify import ensure, read

CONTROLS = PAIRS["extended"]
FULL = ("n01-fullkv-73m-500m", "n02-fullkv-73m-500m")
N_PARAMS = 72_945_683
HISTORY = ("progress/step", "progress/tokens", "train/labels", "optim/lr", "optim/muon_lr")


def validate_settings(left, right):
    """Only key/value and MLP allocation may change, with optional smaller microbatches."""
    for cfg, heads, width in ((left, 2, 1408), (right, 8, 1152)):
        ensure((cfg["n_kv_heads"], cfg["d_ff"]) == (heads, width), "incorrect allocation")
        ensure(
            cfg["n_heads"] == 8
            and cfg["attn_res_blocks"] == 5
            and cfg["d_model"] == 512
            and cfg["n_layers"] == 20,
            "unexpected model",
        )
        ensure(cfg["micro_batch_size"] * cfg["grad_accum_steps"] == 64, "different effective batch")
    ensure(right["micro_batch_size"] <= left["micro_batch_size"] == 16, "microbatch increase")
    allowed = {"d_ff", "n_kv_heads", "micro_batch_size", "grad_accum_steps"}

    def fixed(cfg):
        return {k: v for k, v in cfg.items() if k not in allowed}

    ensure(fixed(left) == fixed(right), "different training settings")


def compare_steps(first, second):
    ensure(len(first) == len(second) == 3815, "incomplete arms")
    ensure(
        all(all(a[k] == b[k] for k in HISTORY) for a, b in zip(first, second, strict=True)),
        "different labels or learning rates",
    )


def check_shapes(weights, cfg):
    kv = cfg["n_kv_heads"] * cfg["d_model"] // cfg["n_heads"]
    width = cfg["d_model"]
    for i in range(cfg["n_layers"]):
        stem = f"layers.{i}."
        for name in ("k_proj", "v_proj"):
            ensure(weights[stem + "attn." + name + ".weight"].shape == (kv, width), "invalid KV width")
        for name in ("gate_proj", "up_proj", "down_proj"):
            shape = (width, cfg["d_ff"]) if name == "down_proj" else (cfg["d_ff"], width)
            ensure(weights[stem + "mlp." + name + ".weight"].shape == shape, "invalid feed-forward width")


def pair(i):
    configs, logs, metadata = [], [], []
    for name in (CONTROLS[i], FULL[i]):
        folder = ROOT / "runs" / name
        receipt = entry(folder, ROOT / "audit" / "runs" / f"{name}-online.json", weights=True)
        ensure(
            receipt["status"] == "matched"
            and receipt["parameters"] == N_PARAMS
            and receipt["tokens"] == 500_000_000,
            "unverified weights",
        )
        cfg = read(folder / "training.json")["config"]
        state = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True, mmap=True)
        ensure(state["config"] == cfg and state["complete"], "checkpoint configuration")
        check_shapes(state["model"], cfg)
        del state
        settings = read(folder / "run.json")["config"]
        ensure(
            settings["seed"] == cfg["seed"] == SEEDS[i]
            and settings["recipe"] == "extended"
            and settings["data_seed"] == 1337
            and (settings["lr"], settings["muon_lr"]) == (0.0048, 0.0024)
            and settings["dynamic_muon"]
            and settings["route_kernel"]
            and settings["pack_projections"]
            and not settings.get("row_order"),
            "wrong conditions",
        )
        if name == FULL[i]:
            ensure(
                settings["n_kv_heads"] == 8 and settings["d_ff"] == 1152, "architecture missing from W&B"
            )
        ensure(
            settings["micro"] == cfg["micro_batch_size"]
            and settings["accumulation"] == cfg["grad_accum_steps"],
            "batch mismatch",
        )
        metadata.append(
            {k: v for k, v in settings.items() if k not in ("micro", "accumulation", "n_kv_heads", "d_ff")}
        )
        configs.append(cfg)
        logs.append(journal(folder))
    ensure(metadata[0] == metadata[1], "different data, optimizer or run configuration")
    validate_settings(*configs)
    compare_steps(*logs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--first", action="store_true")
    args = ap.parse_args()
    pair(0)
    print("First pair matches")
    if not args.first:
        pair(1)
        left, right = (load_pair(names, "extended", N_PARAMS) for names in (CONTROLS, FULL))
        result = summarize(left, right)
        out = ROOT / "audit" / "seeds"
        out.mkdir(exist_ok=True, parents=True)
        write_json(
            out / "fullkv-vs-extended.json", dict(reference="extended", candidate="fullkv", **result)
        )
        print("Two matched seeds", result["results"]["mean"], result["results"]["science"])
