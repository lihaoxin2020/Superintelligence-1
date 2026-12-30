"""Paired loss after dropping labels covered by exact training spans on either side."""
import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from climb.checkpoint import load_model, run_dir
from climb.fetch import ROOT, digest, raw_path
from climb.paired import average, paired_nll
from climb.runtime import DEV, EOS, dev_data, dev_ids, write_json
from climb.spans import AUDIT, PILOTS, union

BLOCK = 8192


def checksum(name):
    if name == "released":
        return digest(raw_path("released") / "model.safetensors")
    return json.loads((run_dir(name) / "complete.json").read_text())["checkpoint_sha256"]


@torch.inference_mode()
def values(name):
    path = AUDIT / f"nll-{run_dir(name).name}.npz"
    receipt = path.with_suffix(".json")
    if path.exists() and receipt.exists():
        record = json.loads(receipt.read_text())
        if (
            record["model"]["sha256"] != checksum(name)
            or record["holdouts"] != dev_ids()
            or record["sha256"] != digest(path)
        ):
            raise ValueError("stale loss cache")
        with np.load(path, allow_pickle=False) as f:
            return {k: f[k] for k in DEV}
    model, info = load_model(name)
    losses = position_costs(model, dev_data())
    AUDIT.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(path, **losses)
    write_json(receipt, dict(model=info, holdouts=dev_ids(), sha256=digest(path)))
    return losses


@torch.inference_mode()
def position_costs(model, samples):
    losses = {}
    for k, buf in samples.items():
        ids = torch.as_tensor(buf.astype(np.int64), device="cuda")
        chunks = []
        for start in range(0, len(buf) - 1, BLOCK):
            part = ids[start : start + BLOCK + 1]
            x = part[:-1].reshape(-1, model.cfg.max_seq_len)
            y = part[1:].view_as(x).masked_fill(x == EOS, -100)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x, eos_token_id=EOS)
                chunks.append(F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none"))
            del logits
        losses[k] = torch.cat(chunks).cpu().float().numpy()
        if not np.isfinite(losses[k]).all():
            raise ValueError("nonfinite per-position loss")
    return losses


def blocks(costs, x, mask):
    if len(mask) != len(x) or len(costs) != len(x) - 1:
        raise ValueError("label alignment")
    # The cost at i predicts token i+1. Drop the target token, not its predecessor.
    keep = (x[:-1] != EOS) & ~mask[1:]
    n = keep.reshape(-1, BLOCK).sum(axis=1)
    if not (n > 0).all():
        raise ValueError("no retained labels in a block")
    totals = (costs * keep).reshape(-1, BLOCK).sum(axis=1, dtype=np.float64)
    return np.column_stack([totals, n])


def compare(left, right, dev, masks, seed=417, reps=10000):
    results, draws = {}, {}
    rng = np.random.default_rng(seed)
    for key in DEV:
        a, b = [blocks(v[key], dev[key], masks[key]) for v in (left, right)]
        results[key], draws[key] = paired_nll(a, b, rng, reps)
    results["mean"] = average(results, draws, DEV)
    return results


def check_replay(name, entries):
    if name == "released":
        expected = json.loads((run_dir("ref-si1-v1.1.0") / "metrics.jsonl").read_text().splitlines()[-1])
    else:
        expected = json.loads((run_dir(name) / "complete.json").read_text())
    if "val/mean_loss" in expected:
        for k, value in entries.items():
            if abs(value - expected[f"val/{k}_loss"]) > 1e-4:
                raise ValueError(f"loss replay mismatch: {name}, {k}")


def report(reference, candidate, widths, streams):
    left = values(reference)
    right = values(candidate)
    dev = dev_data()
    empty = {k: np.zeros_like(v, dtype=bool) for k, v in dev.items()}
    base = compare(left, right, dev, empty)
    for name, col in [(reference, "reference"), (candidate, "candidate")]:
        check_replay(name, {k: r[col] for k, r in base.items()})
    out = dict(reference=reference, candidate=candidate, raw=base, trimmed={})
    for width in widths:
        masks, meta = union(width, streams)
        clean = compare(left, right, dev, masks)
        out["trimmed"][width] = dict(results=clean, filter=meta)
        print(candidate, width, " ".join(f"{k}={v['delta']:+.5f}" for k, v in clean.items()), flush=True)
    file = ROOT / "audit" / "pairs" / f"{candidate}-vs-{reference}-spans.json"
    file.parent.mkdir(exist_ok=True, parents=True)
    write_json(file, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reference")
    ap.add_argument("candidate")
    ap.add_argument("--widths", nargs="+", type=int, default=[16, 32, 64])
    ap.add_argument("--streams", nargs="+", default=PILOTS)
    a = ap.parse_args()
    report(a.reference, a.candidate, a.widths, a.streams)
