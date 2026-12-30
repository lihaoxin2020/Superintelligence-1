"""Score unseen segments on both sides of a curriculum switch at frozen weights."""
import argparse
import json

import numpy as np
import torch

from climb.checkpoint import load_model, run_dir
from climb.fetch import ROOT, digest
from climb.runtime import EOS, Journal, write_json

LENGTH = 2048
SEQUENCES = 8


def sample_offsets(boundary, before_cursor, total, count=64, seed=6904):
    """Draw nonoverlapping groups of 8 consecutive contexts from equal-width adjacent regions."""
    unit = SEQUENCES * LENGTH
    width = min((boundary - before_cursor - 1) // unit, (total - boundary) // unit)
    if width < count:
        raise ValueError("insufficient unseen data for frozen comparison")
    rng = np.random.default_rng(seed)
    offsets = [np.sort(rng.choice(width, size=count, replace=False)) * unit for _ in range(2)]
    offsets[0] = boundary - 1 - width * unit + offsets[0]
    offsets[1] += boundary
    return offsets


@torch.inference_mode()
def score_samples(model, stream, offsets):
    results = []
    device = next(model.parameters()).device
    for offset in offsets:
        seq = torch.as_tensor(
            stream[offset : offset + SEQUENCES * LENGTH + 1].astype(np.int64), device=device
        )
        ids = seq[:-1].view(SEQUENCES, LENGTH)
        targets = seq[1:].view(SEQUENCES, LENGTH).masked_fill(ids == EOS, -100)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(ids, eos_token_id=EOS)
            loss = torch.nn.functional.cross_entropy(
                logits.flatten(0, 1), targets.flatten(), reduction="sum"
            )
        results.append([loss.item(), int((targets != -100).sum())])
        del logits
    return np.asarray(results)


def summarize(samples):
    rng = np.random.default_rng(3815825)
    estimates, draws = [], []
    for s in samples:
        estimates.append(float(s[:, 0].sum() / s[:, 1].sum()))
        indices = rng.integers(0, len(s), size=(10000, len(s)))
        draw = s[indices].sum(axis=1)
        draws.append(draw[:, 0] / draw[:, 1])
    lo, hi = np.quantile(draws[1] - draws[0], [0.025, 0.975])
    return {
        "shift/phase1_loss": estimates[0],
        "shift/phase2_loss": estimates[1],
        "shift/delta": estimates[1] - estimates[0],
        "shift/lower": float(lo),
        "shift/upper": float(hi),
    }


def run(args):
    folder = run_dir(args.snapshot)
    checkpoint = torch.load(folder / "latest.pt", weights_only=True, mmap=True, map_location="cpu")
    cursor = checkpoint["tokens_seen"]
    meta = json.loads((folder / "training.json").read_text())["dataset"]
    dataset = ROOT / "corpus" / f"{meta['recipe']}-{meta['total_tokens']}-{meta['seed']}" / "train.u16"
    if checkpoint["metrics"]["sha256_data"] != meta["sha256"] or digest(dataset) != meta["sha256"]:
        raise ValueError("unmatched snapshot and training data")
    stream = np.memmap(dataset, mode="r", dtype="<u2")
    boundary = meta["phases"][0]["tokens"]
    before, after = sample_offsets(boundary, cursor, len(stream) - 1)
    assert before.min() >= cursor and before.max() + LENGTH * SEQUENCES < boundary <= after.min()
    assert after.max() + LENGTH * SEQUENCES < len(stream)
    model, info = load_model(args.snapshot, completed=False)
    out = run_dir(args.snapshot + "-shift")
    logger = Journal(
        out,
        dict(
            model=info,
            cursor=cursor,
            boundary=boundary,
            data_hash=meta["sha256"],
            recipe=meta["recipe"],
            positions_per_phase=int(len(before) * LENGTH * SEQUENCES),
        ),
        "frozen-checkpoint",
        args.wandb,
        group="phase-effect",
    )
    try:
        samples = [score_samples(model, stream, offsets) for offsets in (before, after)]
        metrics = summarize(samples)
        logger.log(metrics)
        write_json(
            out / "complete.json",
            dict(
                metrics=metrics,
                offsets=[before.tolist(), after.tolist()],
                blocks=[x.tolist() for x in samples],
            ),
        )
    except BaseException:
        logger.close(1)
        raise
    logger.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("snapshot")
    ap.add_argument("--wandb", choices=("online", "offline", "disabled"), default="online")
    run(ap.parse_args())
