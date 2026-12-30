"""Remove a curriculum while preserving every input document, including its truncation."""
import argparse
from collections import Counter
import hashlib
import json

import numpy as np

from climb.fetch import digest
from climb.mix import DATA, EOS
from climb.runtime import write_json


def bounds(stream):
    if len(stream) < 2 or stream[-2] != EOS or stream[-1] != EOS:
        raise ValueError("expected terminal document and lookahead EOS")
    return np.concatenate(([0], np.flatnonzero(stream[:-1] == EOS) + 1))


def multiset(stream, edges):
    """Digest of sorted per-document SHA-256 digests. Repeats count with multiplicity."""
    accumulator = hashlib.sha256()
    signatures = (
        hashlib.sha256(memoryview(stream[a:b])).digest() for a, b in zip(edges[:-1], edges[1:], strict=True)
    )
    for h in sorted(signatures):
        accumulator.update(h)
    return accumulator.hexdigest()


def permute(stream, path, seed):
    edges = bounds(stream)
    before = multiset(stream, edges)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(edges) - 1)
    with path.open("wb") as out:
        for i in order:
            out.write(memoryview(stream[edges[i] : edges[i + 1]]))
        out.write(EOS.to_bytes(2, "little"))
    packed = np.memmap(path, dtype="<u2", mode="r")
    check = bounds(packed)
    if len(packed) != len(stream) or len(check) != len(edges) or multiset(packed, check) != before:
        raise ValueError("document multiset changed")
    return before, len(edges) - 1


def one_phase(phases):
    counts = Counter()
    positions = Counter()
    for p in phases:
        positions.update(p["realized"])
        counts.update(p["documents"])
    return dict(
        tokens=sum(positions.values()),
        weights=dict(positions),
        realized=dict(positions),
        documents=dict(counts),
    )


def shuffle(recipe, tokens=500_000_000, seed=1337, root=DATA):
    parent = root / f"{recipe}-{tokens}-{seed}"
    meta = json.loads((parent / "manifest.json").read_text())
    original = parent / "train.u16"
    if meta["sha256"] != digest(original) or meta["total_tokens"] != tokens or meta["recipe"] != recipe:
        raise ValueError("parent stream mismatch")
    name = recipe + "-shuffled"
    out = root / f"{name}-{tokens}-{seed}"
    out.mkdir(exist_ok=True)
    temp = out / "train.u16.partial"
    before = np.memmap(original, dtype="<u2", mode="r")
    fingerprint, count = permute(before, temp, seed)
    phase = one_phase(meta["phases"])
    if count != sum(phase["documents"].values()) or phase["tokens"] != tokens:
        raise ValueError("source counts changed")
    result = dict(
        meta,
        recipe=name,
        mode="permutation",
        phases=[phase],
        sha256=digest(temp),
        parent=dict(recipe=recipe, sha256=meta["sha256"], phases=meta["phases"]),
        multiset_sha256=fingerprint,
        shuffle="NumPy PCG64 permutation of EOS-delimited documents",
    )
    path = out / "train.u16"
    if path.exists() and digest(path) != result["sha256"]:
        raise ValueError("refusing to overwrite a different stream")
    temp.replace(path)
    write_json(out / "manifest.json", result)
    print(name, count, tokens, fingerprint, result["sha256"], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", choices=("baseline", "quota", "curated"))
    parser.add_argument("--tokens", type=int, default=500_000_000)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    shuffle(args.recipe, args.tokens, args.seed)
