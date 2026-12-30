"""Measure how shuffling packed documents changes the prefix available to each prediction."""

import argparse
from collections import Counter
import hashlib
import random

import numpy as np

from climb.fetch import ROOT, digest
from climb.order import bounds
from climb.runtime import write_json
from climb.verify import ensure, read


def source_ids(meta, edges):
    """Recover the document sampler's independent source draws. Replay no text extraction."""
    ensure(meta["mode"] == "document", "expected a document-weighted stream")
    selected = []
    for phase, stage in enumerate(meta["phases"], 1):
        names = sorted(stage["weights"])
        weights = [stage["weights"][k] for k in names]
        number = sum(stage["documents"].values())
        rng = random.Random(meta["seed"] + phase)
        picked = rng.choices(names, weights=weights, k=number)
        ensure(Counter(picked) == stage["documents"], "selection counts")
        start = len(selected)
        totals = Counter()
        for key, width in zip(picked, np.diff(edges[start : start + number + 1]), strict=True):
            totals[key] += int(width)
        ensure(totals == stage["realized"] and sum(totals.values()) == stage["tokens"], "source positions")
        selected.extend(picked)
    ensure(len(edges) == len(selected) + 1, "number of documents")
    return np.array(selected)


def permutation(edges, order):
    """Start of document i in the permuted file, indexed by the original document number."""
    n = len(edges) - 1
    ensure(n and edges[0] == 0 and np.all(np.diff(edges) > 0), "empty or invalid document")
    ensure(np.array_equal(np.sort(order), np.arange(n)), "invalid permutation")
    other = np.r_[0, np.cumsum(np.diff(edges)[order])]
    starts = np.empty_like(edges[:-1])
    starts[order] = other[:-1]
    return other, starts


def intervals(edges, order, context):
    """Split at every document and every row boundary in either order.

    Within an interval, both uncapped prefix lengths grow by one each position. The
    input of the last prediction in a document is immediately before its EOS. The
    input EOS itself never predicts the first token of the following document.
    """
    ensure(context >= 1, "invalid context")
    other, starts = permutation(edges, order)
    rows = np.arange(0, edges[-1], context, dtype=np.int64)
    new_doc = np.searchsorted(other, rows, side="right") - 1
    row_moved = edges[order[new_doc]] + rows - other[new_doc]
    cuts = np.unique(np.concatenate((edges, rows, row_moved)))
    p = cuts[:-1]
    doc = np.searchsorted(edges, p, side="right") - 1
    width = np.minimum(cuts[1:], edges[doc + 1] - 1) - p
    before = p - edges[doc]
    after = starts[doc] + before
    old_history = np.minimum(before, p % context) + 1
    new_history = np.minimum(before, after % context) + 1
    ensure(np.all(width >= 0) and width.sum() == edges[-1] - len(order), "lost labels")
    return doc, width, old_history, new_history


def totals(width, first, limit):
    # Sum min(first + j, limit) for 0 <= j < width using the arithmetic progression.
    linear = np.clip(limit - first, 0, width)
    return linear * (2 * first + linear - 1) // 2 + (width - linear) * limit


def describe(edges, order, source, context=2048, windows=(2048, 1024)):
    """Compute statistics without allocating one intermediate per training position."""
    doc, width, old, new = intervals(edges, order, context)
    keys, ids = np.unique(source, return_inverse=True)
    ids = ids[doc]
    result = []
    for limit in windows:
        ensure(0 < limit <= context, "unsupported attention window")
        # Once both lengths saturate they are equal through the end of this interval.
        distinct = np.clip(limit - np.minimum(old, new), 0, width)
        fields = dict(
            labels=width,
            original_sum=totals(width, old, limit),
            shuffled_sum=totals(width, new, limit),
            shorter=distinct * (new < old),
            longer=distinct * (new > old),
        )
        grouped = {
            k: np.bincount(ids, weights=v, minlength=len(keys)).astype(np.int64) for k, v in fields.items()
        }
        for i, key in enumerate([*keys, "all"]):
            row = {k: int(v.sum() if i == len(keys) else v[i]) for k, v in grouped.items()}
            n = row["labels"]
            if not n:
                continue
            row.update(
                source=str(key),
                window=limit,
                equal=n - row["shorter"] - row["longer"],
                original_mean=row["original_sum"] / n,
                shuffled_mean=row["shuffled_sum"] / n,
                changed_fraction=(row["shorter"] + row["longer"]) / n,
            )
            result.append(row)
    return result


def trace(edges, order, source, checkpoints):
    """Token counts between checkpoints, splitting spanning documents at either edge."""
    _, shuffled = permutation(edges, order)
    names, ids = np.unique(source, return_inverse=True)
    sizes = np.diff(edges)
    out = []
    for who, start in (("original", edges[:-1]), ("shuffled", shuffled)):
        prior = 0
        for end in checkpoints:
            ensure(prior < end <= edges[-1], "invalid checkpoints")
            spans = np.maximum(0, np.minimum(start + sizes, end) - np.maximum(start, prior))
            counts = np.bincount(ids, weights=spans, minlength=len(names)).astype(np.int64)
            ensure(counts.sum() == end - prior, "source count")
            for name, count in zip(names, counts, strict=True):
                out.append(
                    dict(
                        order=who,
                        start=prior,
                        end=end,
                        source=str(name),
                        positions=int(count),
                        fraction=int(count) / (end - prior),
                    )
                )
            prior = end
    return out


def audit(seed=1337, tokens=500_000_000):
    base = ROOT / "corpus" / f"baseline-{tokens}-{seed}"
    shuffled = ROOT / "corpus" / f"baseline-shuffled-{tokens}-{seed}"
    original = read(base / "manifest.json")
    trial = read(shuffled / "manifest.json")
    ensure(original["sha256"] == digest(base / "train.u16") == trial["parent"]["sha256"], "original")
    ensure(trial["sha256"] == digest(shuffled / "train.u16"), "shuffled")
    stream = np.memmap(base / "train.u16", mode="r", dtype="<u2")
    ensure(len(stream) == tokens + 1 and original["seed"] == trial["seed"] == seed, "size or seed")
    edges = bounds(stream)
    source = source_ids(original, edges)
    order = np.random.default_rng(seed).permutation(len(source))
    replay = hashlib.sha256()
    for i in order:
        replay.update(memoryview(stream[edges[i] : edges[i + 1]]))
    replay.update(memoryview(stream[-1:]))
    ensure(replay.hexdigest() == trial["sha256"], "reconstructed permutation")
    checkpoints = sorted(
        {*range(500 * 131072, tokens, 500 * 131072), original["phases"][0]["tokens"], tokens}
    )
    result = dict(
        original=original["sha256"],
        shuffled=trial["sha256"],
        seed=seed,
        tokens=tokens,
        visibility=describe(edges, order, source),
        sources=trace(edges, order, source, checkpoints),
    )
    path = ROOT / "audit" / shuffled.name
    path.mkdir(exist_ok=True, parents=True)
    write_json(path / "visibility.json", result)
    for row in result["visibility"]:
        if row["source"] == "all":
            print(row)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--tokens", type=int, default=500_000_000)
    args = ap.parse_args()
    audit(**vars(args))
