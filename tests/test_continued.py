"""Verify continuation provenance with a tiny CPU fixture that has no training side effects."""

import json

import pytest
import torch

from climb import checkpoint, continued, selection
from climb.fetch import digest


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def contexts():
    src = dict(
        total_tokens=2_500_000_000,
        lr=0.0048,
        muon_lr=0.0024,
        min_lr=0.00048,
        warmup_steps=100,
        seed=1337,
        cooldown_fraction=0.10,
    )
    return src, {
        **src,
        "total_tokens": 500_000_000,
        "lr": 0.0012,
        "min_lr": 0.00012,
        "muon_lr": 0.0006,
        "cooldown_fraction": 0.4,
    }


def test_guard_fresh_optimizers_and_rates():
    src, other = contexts()
    continued.schedule(src, other)
    for k in ("seed", "warmup_steps", "cooldown_fraction", "lr", "muon_lr", "min_lr", "total_tokens"):
        with pytest.raises(ValueError):
            continued.schedule(src, {**other, k: 0})
    for k in (
        "compile",
        "route_kernel",
        "pack_projections",
        "dynamic_muon",
        "graph_muon",
        "transpose_rows",
    ):
        with pytest.raises(ValueError):
            continued.execution({}, {k: True})
    assert continued.initialize({}, other, {"recipe": "quota"}) is None
    with pytest.raises(ValueError, match="parent"):
        continued.initialize({}, other, {"recipe": "repeat"})
    with pytest.raises(ValueError, match="parent"):
        continued.initialize(dict(start_from="local"), other, {"recipe": "quota"})


def test_only_weights_are_loaded_and_ancestry_persists(tmp_path, monkeypatch):
    src, other = contexts()
    monkeypatch.setattr(continued, "ROOT", tmp_path)
    monkeypatch.setattr(checkpoint, "ROOT", tmp_path)
    root = tmp_path / "runs" / "base"
    root.mkdir(parents=True)
    parent = torch.nn.Linear(5, 2)
    n = sum(x.numel() for x in parent.parameters())
    options = dict(start_from="base", compile=True, pack_projections=True)
    source = dict(recipe="extended", data_hash="stream0", parameters=n, compile=True, pack_projections=True)
    h0 = src["total_tokens"]
    save(root / "run.json", dict(id="parent_id", config=source))
    save(root / "training.json", dict(run_id="parent_id", config=src))
    save(root / "metrics.jsonl", {})
    torch.save(
        dict(
            step=10,
            stage="pretrain",
            complete=True,
            tokens_seen=h0,
            model=parent.state_dict(),
            config=src,
            adam={"must_not_use": True},
        ),
        root / "latest.pt",
    )
    sha = digest(root / "latest.pt")
    save(
        root / "complete.json",
        {"progress/step": 10, "progress/tokens": h0, "sha256_data": "stream0", "checkpoint_sha256": sha},
    )
    audit = tmp_path / "audit"
    save(
        audit / "runs" / "base-online.json",
        dict(
            wandb=dict(id="parent_id"),
            sha256=sha,
            metadata=digest(root / "run.json"),
            metrics=digest(root / "metrics.jsonl"),
        ),
    )
    save(
        audit / "continuation" / "verified.json",
        dict(parent="stream0", matched_masks=True, layout="plan", hashes={"fresh": "stream2"}),
    )
    save(audit / "fresh-500000000-1337" / "summary.json", dict(sha256="stream2"))
    meta = dict(
        recipe="fresh",
        seed=1337,
        layout="plan",
        sha256="stream2",
        parent="stream0",
        total_tokens=other["total_tokens"],
    )
    clone = torch.nn.Linear(5, 2)
    ref = continued.initialize(options, other, meta, clone)
    assert torch.equal(clone.weight, parent.weight) and torch.equal(clone.bias, parent.bias)
    assert ref["sha256"] == sha and ref["tokens"] == h0 and ref["parameters"] == n
    child = tmp_path / "runs" / "child"
    save(
        child / "run.json",
        dict(
            config=dict(
                initial=ref,
                recipe="fresh",
                data_hash="stream2",
                layout="plan",
                parameters=n,
                reset_optimizers=True,
            )
        ),
    )
    torch.save(clone.state_dict(), child / "latest.pt")
    save(
        child / "complete.json",
        dict(source=ref, checkpoint_sha256=digest(child / "latest.pt"), **{"progress/tokens": 500_000_000}),
    )
    nodes = {}
    selection.lineage("child", nodes)
    assert nodes["child"]["tokens"] == 3_000_000_000 and nodes["child"]["base"] == "base"
    assert nodes["base"]["tokens"] == h0 and nodes["child"]["kind"] == "continuation"
    with pytest.raises(ValueError, match="continuation"):
        continued.initialize(options, other, {**meta, "layout": "another"}, clone)
    save(root / "metrics.jsonl", dict(edited=True))
    with pytest.raises(ValueError, match="history"):
        continued.initialize(options, other, meta, clone)
