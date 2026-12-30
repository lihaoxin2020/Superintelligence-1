"""Combine changes learned from one common base. All tensor arithmetic runs locally in FP32."""
import argparse
import json
import math

import torch

from checkpoints import build_payload, save_payload
from climb.checkpoint import load_model, run_dir
from climb.fetch import digest
from climb.runtime import Journal, nparams, revision, write_json


def require_ancestor(base_digest, variant):
    current = variant
    traversed = set()
    while current["sha256"] != base_digest:
        if current["sha256"] in traversed:
            raise ValueError("cycle in parent receipts")
        traversed.add(current["sha256"])
        name = current["source"]
        if name == "released" or "/" in name:
            raise ValueError("models do not share the requested parent")
        record = json.loads((run_dir(name) / "complete.json").read_text())
        if record["checkpoint_sha256"] != current["sha256"] or "source" not in record:
            raise ValueError(f"missing parent link at {name}")
        current = record["source"]


@torch.no_grad()
def combine(model, components):
    """Mutate a freshly loaded model. Use each named parameter only once, including tied weights."""
    if not components or any(not math.isfinite(w) or w <= 0 for w, _ in components):
        raise ValueError("expected finite positive weights")
    target = dict(model.named_parameters())
    sources = [(weight, dict(m.named_parameters())) for weight, m in components]
    for _, source in sources:
        if source.keys() != target.keys() or any(val.shape != source[k].shape for k, val in target.items()):
            raise ValueError("different parameter shapes")
    norm = base_norm = 0.0
    branch_norms = [0.0] * len(sources)
    product = 0.0
    for key, t in target.items():
        if t.dtype != torch.float32:
            raise ValueError("expected FP32 master weights")
        deltas = [source[key] - t for _, source in sources]
        if len(deltas) == 2:
            product += float((deltas[0] * deltas[1]).sum(dtype=torch.float64))
        net = torch.zeros_like(t)
        for j, ((weight, _), delta) in enumerate(zip(sources, deltas, strict=True)):
            net.add_(delta, alpha=weight)
            branch_norms[j] += float(delta.square().sum(dtype=torch.float64))
        base_norm += float(t.square().sum(dtype=torch.float64))
        norm += float(net.square().sum(dtype=torch.float64))
        t.add_(net)
        if not torch.isfinite(t).all():
            raise ValueError(f"non-finite combined weights at {key}")
    stats = {"blend/relative_change": math.sqrt(norm / base_norm)}
    stats.update({f"blend/component_{i+1}": math.sqrt(v / base_norm) for i, v in enumerate(branch_norms)})
    if len(sources) == 2 and min(branch_norms) > 0:
        stats["blend/cosine"] = product / math.sqrt(branch_norms[0] * branch_norms[1])
    return stats


def build(a):
    folder = run_dir(a.name)
    if (folder / "latest.pt").exists() or (folder / "run.json").exists():
        raise FileExistsError(folder)
    model, base = load_model(a.base, device="cpu")
    branches = []
    specs = []
    seen = {base["sha256"]}
    for value in a.component:
        name, weight = value.rsplit("=", 1)
        branch, ref = load_model(name, device="cpu")
        require_ancestor(base["sha256"], ref)
        if ref["sha256"] in seen:
            raise ValueError("duplicate component")
        seen.add(ref["sha256"])
        branches.append((float(weight), branch))
        specs.append(dict(weight=float(weight), checkpoint=ref))
    if not nparams(model) < 100_000_000:
        raise ValueError("parameter limit exceeded")
    stats = combine(model, branches)
    setup = dict(base=base, parameters=nparams(model), components=specs, commit=revision())
    logger = Journal(folder, setup, "blend", mode=a.wandb, group="combined")
    try:
        path = folder / "latest.pt"
        save_payload(str(path), build_payload(model.cfg, "blend", 0, model, complete=True, metrics=stats))
        write_json(
            folder / "complete.json",
            dict(checkpoint_sha256=digest(path), source=base, metrics=stats, **setup),
        )
        logger.log(stats)
    except BaseException:
        logger.close(1)
        raise
    logger.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument(
        "--component", action="append", required=True, help="parent-derived run name=coefficient"
    )
    ap.add_argument("--wandb", choices=["online", "offline", "disabled"], default="online")
    build(ap.parse_args())
