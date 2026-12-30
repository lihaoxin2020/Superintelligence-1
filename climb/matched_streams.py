"""Draw two 500M continuations with the same source, boundaries and label mask at every position."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import random

import numpy as np

from climb.fetch import ROOT, digest
from climb.long_mix import check
from climb.mix import DATA, EOS, Pool, quotas
from climb.repetition import boundaries, recover
from climb.runtime import write_json
from climb.verify import ensure, read

PARENT = "extended-2500000000-1337"
SEED = 1337
RECIPES = ("repeat", "fresh")
OUTPUT = ROOT / "audit" / "continuation"
PARTS = (350_000_000, 150_000_000)
TOTAL = sum(PARTS)
WEIGHTS = dict(
    fineweb_edu=25,
    fineweb_dedup=21,
    finemath4=22,
    finemath=7,
    cosmo2=6,
    cosmopedia=2,
    stackv2_edu=6,
    nemotron_math=3,
    stackexchange=3,
    code_reasoning=1.5,
    wiki=1,
    natural_reasoning=1,
    nemotron_science=1,
    openwebmath=0.5,
)
SOURCES = sorted(WEIGHTS)


def exact_subset(rows, budget):
    """Take a randomized prefix. Finish the exact quota via subset sum on a short tail."""
    ensure(budget > 0 and all(r[0] > 0 for r in rows), "positive lengths and quota required")
    if sum(r[0] for r in rows) < budget:
        raise ValueError("not enough equal-length pairs")
    left = budget
    prefix = 0
    for size, *_ in rows:
        if left - size < 32768:
            break
        prefix += 1
        left -= size
    keep = rows[:prefix]
    trail = []
    # Bit k means that at least one subset of the tail has length k.
    sums = 1
    cap = (1 << (left + 1)) - 1
    target = 1 << left
    for i in range(prefix, len(rows)):
        width = rows[i][0]
        if width > left:
            continue
        old = sums
        sums |= (old << width) & cap
        if sums != old:
            trail.append((i, old))
        if sums & target:
            break
    if not sums & target:
        raise ValueError("cannot meet quota without splitting a pair")
    used = set()
    for i, prior in reversed(trail):
        if not prior & (1 << left):
            used.add(i)
            left -= rows[i][0]
    ensure(left == 0, "failed to reconstruct exact length")
    tail = [row for i, row in enumerate(rows[prefix:], prefix) if i not in used]
    keep.extend(rows[i] for i in sorted(used))
    ensure(sum(r[0] for r in keep) == budget, "incorrect total")
    return keep, tail


def pair_lengths(prior, fresh, seed):
    """One use per document. Entries have shape (position count, pool row)."""
    rng = random.Random(seed)
    rng.shuffle(prior)
    rng.shuffle(fresh)
    choices = defaultdict(list)
    for n, i in prior:
        choices[n].append(i)
    pairs = []
    for n, j in fresh:
        queue = choices.get(n)
        if queue:
            pairs.append((n, queue.pop(), j))
    rng.shuffle(pairs)
    return pairs


def document(pool, idx):
    return pool.tokens[int(pool.ends[idx]) : int(pool.ends[idx + 1])]


def parent():
    folder = DATA / PARENT
    meta = read(folder / "manifest.json")
    ensure(
        meta["sha256"]
        == digest(folder / "train.u16")
        == read(ROOT / "audit" / PARENT / "summary.json")["sha256"],
        "H01 inputs",
    )
    ensure(
        meta["seed"] == SEED and meta["total_tokens"] == 2_500_000_000 and sum(WEIGHTS.values()) == 100,
        "parent schedule",
    )
    buf = np.memmap(folder / "train.u16", dtype="<u2", mode="r")
    edges = boundaries(buf)
    names = recover(meta, edges)
    return meta, buf, edges, names


def inventory(meta, buf, edges, names):
    """Resolve each H01 draw to a raw pool index, verifying the token sequence."""
    pools = {k: Pool(k, DATA / "extended", SEED) for k in meta["pools"]}
    ensure(all(pool.meta == meta["pools"][k] for k, pool in pools.items()), "pool metadata")
    seen = set()
    content = set()
    old = defaultdict(list)
    # Both normalized source fingerprints and exact packed content are excluded from the fresh side.
    for i, k in enumerate(names.tolist()):
        p = pools[k]
        while True:
            row = p.order.pop()
            identity = int(p.hashes[row])
            if identity not in seen:
                break
            p.collisions += 1
        seen.add(identity)
        doc = document(p, row)
        original = buf[edges[i] : edges[i + 1]]
        size = len(original)
        ensure(
            len(doc) >= size
            and original[-1] == doc[-1] == EOS
            and np.array_equal(doc[: size - 1], original[:-1]),
            "incorrect H01 draw",
        )
        key = sha256(original).digest()
        if k in WEIGHTS and key not in content and size == len(doc):
            old[k].append((size, row))
        content.add(key)
    ensure(
        {k: p.collisions for k, p in pools.items()} == meta["cross_source_duplicates"], "parent duplicates"
    )
    ensure(len(seen) == len(names), "parent identity count")
    print("parent checked", len(seen), len(content), flush=True)
    return pools, old, seen, content


def layout(meta, buf, edges, names):
    pools, old, seen, content = inventory(meta, buf, edges, names)
    plan = [[] for _ in PARTS]
    availability = {}
    # Give the higher-threshold FineMath pool priority on overlap.
    for k in sorted(SOURCES, key=lambda k: (k != "finemath4", k)):
        pool = pools[k]
        new = []
        for j in pool.order:
            identity = int(pool.hashes[j])
            if identity in seen:
                continue
            doc = document(pool, j)
            key = sha256(doc).digest()
            if key in content:
                continue
            seen.add(identity)
            content.add(key)
            new.append((len(doc), j))
        pairs = pair_lengths(old[k], new, f"{SEED}:pair:{k}")
        availability[k] = sum(row[0] for row in pairs)
        counts = []
        for phase, total in enumerate(PARTS):
            chosen, pairs = exact_subset(pairs, quotas(WEIGHTS, total)[k])
            plan[phase].extend((SOURCES.index(k), *pair) for pair in chosen)
            counts.append(len(chosen))
        print(k, availability[k], counts, flush=True)
    for phase, part in enumerate(plan, 1):
        random.Random(f"{SEED}:part:{phase}").shuffle(part)
    return pools, plan, availability


def commit_manifest(path, payload):
    if path.exists():
        ensure(read(path) == payload, f"refusing to replace different receipt {path.name}")
    else:
        write_json(path, payload)


def emit(meta, pools, plan, available):
    OUTPUT.mkdir(exist_ok=True, parents=True)
    packed = np.asarray([row for part in plan for row in part], dtype="<u8")
    ids = OUTPUT / "layout.u64"
    expected = sha256(packed).hexdigest()
    if ids.exists():
        ensure(expected == digest(ids), "old pair selection differs")
    else:
        temp = ids.with_suffix(".partial")
        packed.tofile(temp)
        temp.replace(ids)
    phases = []
    for total, part in zip(PARTS, plan, strict=True):
        counts = Counter()
        lengths = Counter()
        for s, n, _, _ in part:
            k = SOURCES[s]
            counts[k] += 1
            lengths[k] += n
        ensure(sum(lengths.values()) == total and lengths == quotas(WEIGHTS, total), "phase allocation")
        phases.append(dict(tokens=total, weights=WEIGHTS, realized=dict(lengths), documents=dict(counts)))
    hashes = {}
    for side, key in enumerate(RECIPES):
        directory = DATA / f"{key}-{TOTAL}-{SEED}"
        directory.mkdir(exist_ok=True, parents=True)
        temp = directory / "train.u16.partial"
        path = directory / "train.u16"
        with temp.open("wb") as f:
            for part in plan:
                for s, n, i, j in part:
                    doc = document(pools[SOURCES[s]], (i, j)[side])
                    ensure(len(doc) == n and doc[-1] == EOS, "changed length")
                    f.write(doc)
            f.write(EOS.to_bytes(2, "little"))
        ensure(temp.stat().st_size == 2 * (TOTAL + 1), "output extent")
        hashes[key] = digest(temp)
        if path.exists():
            ensure(digest(path) == hashes[key], "existing output differs")
            temp.unlink()
        else:
            temp.replace(path)
        summary = dict(
            recipe=key,
            seed=SEED,
            total_tokens=TOTAL,
            eos=EOS,
            mode="matched",
            phases=phases,
            parent=meta["sha256"],
            layout=expected,
            pools={k: pools[k].meta for k in SOURCES},
            sha256=hashes[key],
        )
        commit_manifest(directory / "manifest.json", summary)
    commit_manifest(
        OUTPUT / "paired.json",
        dict(
            hashes=hashes,
            parent=meta["sha256"],
            layout=expected,
            sources=SOURCES,
            available=available,
            documents=len(packed),
            labels=TOTAL - len(packed),
        ),
    )
    print("built", hashes, len(packed), flush=True)


def verify():
    """Check emitted records independently, including membership for each document."""
    meta, buf, edges, names = parent()
    receipt = read(OUTPUT / "paired.json")
    path = OUTPUT / "layout.u64"
    ensure(
        receipt["layout"] == digest(path)
        and receipt["parent"] == meta["sha256"]
        and receipt["sources"] == SOURCES,
        "selection changed",
    )
    ids = np.fromfile(path, dtype="<u8").reshape(-1, 4)
    folders = [DATA / f"{k}-{TOTAL}-{SEED}" for k in RECIPES]
    streams = [np.memmap(p / "train.u16", mode="r", dtype="<u2") for p in folders]
    offsets = boundaries(streams[0])
    ensure(
        np.array_equal(np.diff(offsets), ids[:, 1]) and np.array_equal(offsets, boundaries(streams[1])),
        "unmatched masks",
    )
    ensure(
        len(ids) == receipt["documents"] == TOTAL - receipt["labels"] and offsets[-1] == TOTAL,
        "token accounting",
    )
    for k, p in zip(RECIPES, folders, strict=True):
        ensure(
            digest(p / "train.u16") == receipt["hashes"][k] == read(p / "manifest.json")["sha256"],
            "output stream changed",
        )
    pools = {k: Pool(k, DATA / "extended", SEED) for k in meta["pools"]}
    # Each consumed index is either selected or skipped because an earlier copy was selected.
    normalized = set()
    for k, p in pools.items():
        cut = meta["cross_source_duplicates"][k] + sum(
            phase["documents"].get(k, 0) for phase in meta["phases"]
        )
        normalized.update(p.hashes[p.order[-cut:]].tolist())
    ensure(len(normalized) == len(names), "incorrect consumed pool prefix")
    raw = set()
    by_source = defaultdict(set)
    for k, a, b in zip(names.tolist(), edges[:-1], edges[1:], strict=True):
        key = sha256(buf[a:b]).digest()
        raw.add(key)
        if k in WEIGHTS:
            by_source[k].add(key)
    prior, new = streams
    selected = set()
    totals = [Counter(), Counter()]
    counts = [Counter(), Counter()]
    for (s, n, i, j), a, b in zip(ids.tolist(), offsets[:-1], offsets[1:], strict=True):
        k = SOURCES[s]
        p = pools[k]
        ensure(b <= PARTS[0] or a >= PARTS[0], "phase split a pair")
        phase = int(a >= PARTS[0])
        totals[phase][k] += n
        counts[phase][k] += 1
        left, right = prior[a:b], new[a:b]
        ensure(
            np.array_equal(left, document(p, i)) and np.array_equal(right, document(p, j)),
            "source or token mismatch",
        )
        key_a, key_b = sha256(left).digest(), sha256(right).digest()
        ensure(
            key_a in by_source[k]
            and key_b not in raw
            and int(p.hashes[i]) in normalized
            and int(p.hashes[j]) not in normalized,
            "document exposure",
        )
        ensure(key_a not in selected and key_b not in selected, "duplicate token sequence")
        selected.update([key_a, key_b])
        normalized.add(int(p.hashes[j]))
    for phase, total in enumerate(PARTS):
        ensure(totals[phase] == quotas(WEIGHTS, total), "source allocation")
        for f in folders:
            reported = read(f / "manifest.json")["phases"][phase]
            ensure(
                reported["documents"] == counts[phase] and reported["realized"] == totals[phase],
                "source claims",
            )
    for k in RECIPES:
        check(k, TOTAL, SEED)
    commit_manifest(
        OUTPUT / "verified.json",
        dict(
            **receipt,
            matched_masks=True,
            new_complete_documents=len(ids),
            repeated_complete_documents=len(ids),
            selection=digest(OUTPUT / "paired.json"),
        ),
    )
    print("verified", len(ids), receipt["labels"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", action="store_true")
    if ap.parse_args().verify:
        verify()
    else:
        values = parent()
        emit(values[0], *layout(*values))
