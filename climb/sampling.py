"""Explain the document-to-token conversion using pool lengths and sampling replicates."""
import argparse
import json

import numpy as np

from climb.fetch import ROOT
from climb.mix import DATA
from climb.runtime import write_json


def expected_share(parts, names, means):
    total = sum(p["tokens"] for p in parts)
    proposed, predicted, observed = np.zeros((3, len(names)))
    for p in parts:
        weights = np.asarray([p["weights"].get(k, 0.0) for k in names], dtype=float)
        contribution = weights * means
        proposed += weights / weights.sum() * p["tokens"] / total
        predicted += contribution / contribution.sum() * p["tokens"] / total
        observed += np.asarray([p["realized"].get(k, 0) for k in names], dtype=float) / total
    return proposed, predicted, observed


def draws(rng, parts, names, arrays):
    """Simulate random draws on these finite pools. Ignore cross-source duplicate hashes."""
    shuffled = [rng.permutation(a) for a in arrays]
    offsets = np.zeros(len(names), dtype=np.int64)
    totals = np.zeros_like(offsets)
    for p in parts:
        weights = np.array([p["weights"].get(k, 0.0) for k in names], dtype=float)
        weights /= weights.sum()
        remaining = p["tokens"]
        while remaining > 0:
            ids = rng.choice(len(names), size=4096, p=weights)
            lengths = np.zeros(len(ids), dtype=np.int64)
            for i in range(len(names)):
                idx = np.flatnonzero(ids == i)
                available = shuffled[i][offsets[i] : offsets[i] + len(idx)]
                lengths[idx[: len(available)]] = available
            stop = min(len(ids), np.searchsorted(np.cumsum(lengths), remaining) + 1)
            valid = ids[:stop]
            sizes = lengths[:stop]
            if (sizes == 0).any():
                return None
            now = int(sizes.sum())
            if now > remaining:
                sizes[-1] -= now - remaining
                now = remaining
            offsets += np.bincount(valid, minlength=len(names))
            np.add.at(totals, valid, sizes)
            remaining -= now
    return totals / totals.sum()


def audit(n, seed, reps):
    src = DATA / f"baseline-{n}-{seed}"
    meta = json.loads((src / "manifest.json").read_text())
    dest = ROOT / "audit" / src.name
    dest.mkdir(parents=True, exist_ok=True)
    names = sorted(meta["pools"])
    pools = [
        np.diff(np.fromfile(DATA / "pools" / k / "offsets.u64", dtype="<u8")).astype(np.int64)
        for k in names
    ]
    for k, p in zip(names, pools, strict=True):
        if len(p) != meta["pools"][k]["documents"] or int(p.sum()) != meta["pools"][k]["tokens"]:
            raise ValueError("pool metadata changed")
    means = np.array([p.mean() for p in pools])
    target, expected, actual = expected_share(meta["phases"], names, means)
    rng = np.random.default_rng(20592)
    samples = [draws(rng, meta["phases"], names, pools) for _ in range(reps)]
    success = [s for s in samples if s is not None]
    if not success:
        raise ValueError("all replicates exhausted a pool")
    low, median, high = np.quantile(success, [0.025, 0.5, 0.975], axis=0)
    recorded = {}
    for i, k in enumerate(names):
        recorded[k] = dict(
            mean_length=means[i],
            target=target[i],
            predicted=expected[i],
            observed=actual[i],
            q025=low[i],
            q500=median[i],
            q975=high[i],
        )
    result = dict(
        sources=recorded,
        attempts=reps,
        complete=len(success),
        seed=20592,
        tv_document_target=float(np.abs(actual - target).sum() / 2),
        tv_length_model=float(np.abs(actual - expected).sum() / 2),
    )
    write_json(dest / "sampling.json", result)
    print({k: v for k, v in result.items() if k != "sources"})
    for k in ("fineweb_edu", "arxiv", "code_reasoning", "nemotron_code"):
        print(k, {key: round(value, 5) for key, value in recorded[k].items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokens", type=int, default=500_000_000)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--replicates", type=int, default=256)
    a = ap.parse_args()
    audit(a.tokens, a.seed, a.replicates)
