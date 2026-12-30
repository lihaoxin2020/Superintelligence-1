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
