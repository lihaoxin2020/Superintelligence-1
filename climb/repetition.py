"""Estimate the share of training windows with an exact copy in an earlier document."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import random
import subprocess
import tempfile

import numpy as np

from climb.fetch import ROOT, digest
from climb.mix import EOS, quotas
from climb.order_audit import source_ids
from climb.runtime import write_json
from climb.spans import PILOTS, compile_scanner
from climb.verify import ensure, read

STREAMS = (*PILOTS, "extended-2500000000-1337")
N = 131072
WIDTHS = (64, 16, 256)
SEED = 386119


def boundaries(stream):
    """Collect end offsets without allocating a bool for every position at once."""
    ensure(len(stream) >= 2 and stream[-2] == stream[-1] == EOS, "end markers")
    chunks = [np.array([0], dtype=np.int64)]
    chunk = 1 << 23
    for i in range(0, len(stream) - 1, chunk):
        ids = stream[i : min(i + chunk, len(stream) - 1)]
        chunks.append(np.flatnonzero(ids == EOS) + i + 1)
    return np.concatenate(chunks)


def recover(meta, edges):
    """Recover source IDs by replaying only the choices made by mix.pack."""
    if meta["mode"] == "document":
        return source_ids(meta, edges)
    ensure(meta["mode"] == "token", "unknown source sampler")
    selected = []
    for phase, stage in enumerate(meta["phases"], 1):
        targets = quotas(stage["weights"], stage["tokens"])
        names = sorted(targets)
        pools = meta["pools"]
        rng = random.Random(meta["seed"] + phase)
        used = Counter()
        counts = Counter()
        for _ in range(sum(stage["documents"].values())):
            probs = [
                max(0, targets[n] - used[n]) * pools[n]["documents"] / pools[n]["tokens"] for n in names
            ]
            name = rng.choices(names, weights=probs, k=1)[0]
            pos = len(selected)
            used[name] += int(edges[pos + 1] - edges[pos])
            counts[name] += 1
            selected.append(name)
        ensure(counts == stage["documents"], "document draws")
        ensure(used == targets == stage["realized"], "source positions")
    ensure(len(selected) == len(edges) - 1, "document total")
    return np.asarray(selected)


def draw(edges, width, size):
    """A document of length L including EOS contributes max(0,L-width) starts."""
    ensure(width > 0 and size > 0 and edges[0] == 0 and (np.diff(edges) > 0).all(), "invalid extent")
    ends = np.cumsum(np.maximum(0, np.diff(edges) - width))
    ensure(ends[-1] >= size, "too few eligible windows")
    rng = np.random.default_rng(SEED + width)
    offsets = np.sort(rng.choice(ends[-1], size=size, replace=False))
    doc = np.searchsorted(ends, offsets, side="right")
    first = edges[doc] + offsets - np.r_[0, ends][doc]
    ensure(np.all(first + width < edges[doc + 1]), "crossing an end marker")
    return int(ends[-1]), first, doc


def first_positions(binary, path, stream, starts, width, temp):
    """A rolling index proposes a match. Check token equality again outside the scanner."""
    sample = temp / "samples.u16"
    output = temp / "positions.u64"
    output.unlink(missing_ok=True)
    with sample.open("wb") as f:
        for pos in np.array_split(starts, 32):
            window = stream[pos[:, None] + np.arange(width)]
            ensure(not (window == EOS).any(), "boundary inside sample")
            window.tofile(f)
    subprocess.run([str(binary), "--first", str(sample), str(path), str(width), str(output)], check=True)
    result = np.fromfile(output, dtype="<u8").astype("int64")
    ensure(
        result.shape == starts.shape and (result >= 0).all() and (result <= starts).all(), "missing sample"
    )
    idx = np.arange(width)
    for pos in np.array_split(np.flatnonzero(starts != result), 32):
        ensure(
            np.array_equal(stream[result[pos, None] + idx], stream[starts[pos, None] + idx]),
            "unequal windows",
        )
    return result


def wilson(proportion, n):
    """Approximate 95% interval. Ignores the very small finite-population correction."""
    z = 1.959963984540054
    var = proportion * (1 - proportion)
    center = proportion + z**2 / (2 * n)
    radius = z * (var / n + z**2 / (4 * n * n)) ** 0.5
    denom = 1 + z**2 / n
    return max(0.0, (center - radius) / denom), min(1.0, (center + radius) / denom)


def summarize(edges, names, starts, docs, first):
    past = np.searchsorted(edges, first, side="right") - 1
    older = past < docs
    same_doc = (past == docs) & (first < starts)
    left, right = names[past], names[docs]
    cross = older & (left != right)
    groups = {}
    for key in ["all", *np.unique(right).tolist()]:
        mask = np.ones(len(starts), dtype=bool) if key == "all" else (right == key)
        n = int(mask.sum())
        count = int((older & mask).sum())
        different = int((cross & mask).sum())
        low, high = wilson(count / n, n)
        groups[key] = dict(
            n=n,
            earlier_doc=count,
            share=count / n,
            low=low,
            high=high,
            same_source=count - different,
            other_source=different,
            within_document=int((same_doc & mask).sum()),
        )
    transfers = Counter(zip(left[cross].tolist(), right[cross].tolist(), strict=True))
    return groups, [dict(first=a, later=b, n=k) for (a, b), k in transfers.most_common()]


def audit(name, binary, temp, widths=WIDTHS):
    ensure(name in STREAMS, "unknown stream")
    path = ROOT / "corpus" / name / "train.u16"
    meta = read(path.with_name("manifest.json"))
    ensure(digest(path) == meta["sha256"], "training digest")
    stream = np.memmap(path, mode="r", dtype="<u2")
    ensure(len(stream) == meta["total_tokens"] + 1, "training length")
    edges = boundaries(stream)
    names = recover(meta, edges)
    print(name, len(names), "document assignments checked", flush=True)
    for width in widths:
        count, starts, docs = draw(edges, width, N)
        first = first_positions(binary, path, stream, starts, width, temp)
        groups, pairs = summarize(edges, names, starts, docs, first)
        fingerprints = [hashlib.sha256(memoryview(a)).hexdigest() for a in (starts, first)]
        record = dict(
            stream=name,
            sha256=meta["sha256"],
            width=width,
            eligible=count,
            seed=SEED + width,
            positions_sha256=fingerprints,
            groups=groups,
            pairs=pairs,
        )
        dest = ROOT / "audit" / "repetition"
        dest.mkdir(exist_ok=True, parents=True)
        write_json(dest / f"{name}-{width}.json", record)
        print(name, width, count, groups["all"], pairs[:2], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--streams", nargs="+", choices=STREAMS, default=STREAMS)
    ap.add_argument("--widths", nargs="+", type=int, choices=WIDTHS, default=WIDTHS)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory(dir=ROOT / "audit") as tmp:
        temp = Path(tmp)
        binary = temp / "scanner"
        compile_scanner(binary)
        for key in args.streams:
            audit(key, binary, temp, args.widths)
