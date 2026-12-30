"""Load a local training run or the published checkpoint without executing remote code."""
import json
from pathlib import Path

import torch

from climb.architecture import PilotConfig, architecture
from climb.fetch import ROOT, SOURCES, digest, raw_path
from climb.runtime import nparams, released_model


def run_dir(name):
    if not name or name in (".", "..") or Path(name).name != name:
        raise ValueError("Expected a local run name")
    return ROOT / "runs" / name


def load_model(name, device="cuda", *, completed=True):
    if name == "released":
        model = released_model(device)
        return model, dict(
            source=SOURCES["released"]["repo"],
            revision=SOURCES["released"]["rev"],
            parameters=nparams(model),
            sha256=digest(raw_path("released") / "model.safetensors"),
        )
    folder = run_dir(name)
    path = folder / "latest.pt"
    checksum = digest(path)
    if completed:
        receipt = json.loads((folder / "complete.json").read_text())
        if receipt["checkpoint_sha256"] != checksum:
            raise ValueError(f"Invalid checkpoint digest for {name}")
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if completed and not state["complete"]:
        raise ValueError("checkpoint is incomplete")
    cfg = PilotConfig(**state["config"])
    model = architecture(cfg)
    model.load_state_dict(state["model"], strict=True)
    if cfg.tie_embeddings and model.lm_head.weight is not model.tok_emb.weight:
        raise ValueError("Weight tying lost")
    return model.to(device).eval(), dict(
        source=name, stage=state["stage"], step=state["step"], parameters=nparams(model), sha256=checksum
    )


def development_snapshot(name, suite):
    """Check an intermediate pretraining checkpoint against its own training journal."""
    if suite != "dev" or not name.startswith("snapshot-"):
        raise ValueError("intermediate checkpoints are for development only")
    folder = run_dir(name)
    training = json.loads((folder / "training.json").read_text())
    parent = run_dir(training["args"]["name"])
    run = json.loads((parent / "run.json").read_text())
    if training["run_id"] != run["id"] or digest(folder / "training.json") != digest(
        parent / "training.json"
    ):
        raise ValueError("snapshot and original run disagree")
    saved = torch.load(folder / "latest.pt", mmap=True, map_location="cpu", weights_only=True)
    step = saved["step"]
    requested = training["args"]["snapshot_step"]
    steps = [requested] if isinstance(requested, int) else requested
    if (
        saved["stage"] != "pretrain"
        or saved["complete"]
        or step not in steps
        or step < 1
        or name != f"snapshot-{parent.name}-{step:04d}"
    ):
        raise ValueError("unrecognized snapshot")
    with (parent / "metrics.jsonl").open() as journal:
        row = next((json.loads(line) for i, line in enumerate(journal, 1) if i == step), None)
    if (
        not row
        or row["progress/step"] != step
        or row["progress/tokens"] != saved["tokens_seen"]
        or saved["metrics"]["sha256_data"] != run["config"]["data_hash"]
        or "val/mean_loss" not in saved["metrics"]
        or any(v != row.get(k) for k, v in saved["metrics"].items() if k != "sha256_data")
    ):
        raise ValueError("snapshot cursor, stream or metrics changed")
    return dict(parent=parent.name, step=step, tokens=saved["tokens_seen"], loss=row["val/mean_loss"])
