"""Match extra TinyGSM questions by shard and exact operation count, then replay each lesson."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import chain

import xxhash

from climb.arithmetic_data import extract
from climb.audit import exact_hits
from climb.check_math import targets
from climb.decimal_practice import DECIMAL, files
from climb.decimals import extract as decimal_trace
from climb.equations import number
from climb.expand import strict_guard
from climb.fetch import ROOT, digest
from climb.instruction import Corpus, Writer, guarded
from climb.near_math import protected, user_text
from climb.practice import DATA, examples
from climb.practice_build import (
    EXTRA_NAMES,
    EXTRA_OUTPUT,
    OUTPUT,
    check_pair,
    exclusions,
    template,
    versions,
)
from climb.prepare import tokenizer
from climb.runtime import write_json
from climb.verify import read, ensure

TYPES = ("decimal", "integer")
NAMES = {key: ("tiny_" + key + "_plain", "tiny_" + key + "_named") for key in TYPES}
AUDIT = ROOT / "audit" / "practice-decimal.json"
MAXIMUM = 262144
SEED = 88391


def previous(tok):
    seen = exclusions(tok)
    extra = read(EXTRA_OUTPUT)
    old = Corpus(EXTRA_NAMES[0], directory=DATA)
    ensure(
        old.meta == extra["datasets"][EXTRA_NAMES[0]] and old.meta["sources"]["exclude"] == digest(OUTPUT),
        "extra corpus changed",
    )
    for i in range(len(old)):
        ids, n = old[i]
        seen.add(template(user_text(tok, ids[:n].tolist())))
    ensure(len(seen) == extra["combined_templates"] == 2**20, "prior templates")
    return seen


def scan_rows(directory, paths, hashes):
    for shard, (path, sha) in enumerate(zip(paths, hashes, strict=True)):
        values = directory / (path.stem + ".tsv")
        meta = read(values.with_suffix(".json"))
        ensure(meta["source"] == sha and digest(values) == meta["sha256"], "scan checksum")
        prev = -1
        counts = Counter()
        with values.open() as stream:
            for row in stream:
                num, k, hexcode = row.split()
                key = bytes.fromhex(hexcode)
                i, depth = int(num), int(k)
                ensure(prev < i < meta["rows"] and 1 <= depth <= 7 and len(key) == 16, "row in scan")
                counts[k] += 1
                yield (shard, i, depth, key)
                prev = i
        ensure(dict(counts) == meta["eligible"], "scan row totals")


def select(decimal, integer, blocked, maximum=MAXIMUM):
    """Rank within each shard and operation count, pair by rank and sample pairs together."""
    ensure(maximum >= 1, "invalid example count")
    seen = set(blocked)
    pools = []
    for rows in (decimal, integer):
        buckets = defaultdict(list)
        for shard, i, depth, key in rows:
            if key in seen:
                continue
            seen.add(key)
            buckets[shard, depth].append((xxhash.xxh3_64_intdigest(key, seed=SEED), i, key))
        pools.append(buckets)
    matches = []
    for (shard, k), dec in pools[0].items():
        control = pools[1][shard, k]
        for d, i in zip(sorted(dec), sorted(control)):
            rank = xxhash.xxh3_64_intdigest(d[2] + i[2], seed=SEED + 1)
            matches.append((rank, shard, k, d[1], i[1], d[2], i[2]))
    chosen = {}
    n = min(maximum, len(matches))
    ensure(n > 0, "no pairs")
    for _, shard, depth, d, i, dk, ik in sorted(matches)[:n]:
        chosen[shard, d] = ("decimal", depth, dk)
        chosen[shard, i] = ("integer", depth, ik)
    ensure(len(chosen) == n * 2, "repeated row")
    print(
        "Available templates",
        *(sum(map(len, p.values())) for p in pools),
        "matched",
        len(matches),
        "selected",
        n,
        flush=True,
    )
    return chosen


def calculate_selection(tok):
    paths = files()
    blocked = previous(tok)
    hashes = [digest(p) for p in paths]
    chosen = select(scan_rows(DECIMAL, paths, hashes), scan_rows(DATA, paths, hashes), blocked)
    meta = dict(data=hashes, exclude=[digest(OUTPUT), digest(EXTRA_OUTPUT)], seed=SEED, maximum=MAXIMUM)
    for kind, folder in zip(TYPES, (DECIMAL, DATA), strict=True):
        meta[kind] = [digest(folder / (p.stem + ".tsv")) for p in paths]
    return paths, blocked, chosen, meta


def validate(groups, n):
    ensure(
        n > 0 and groups["integer"] == groups["decimal"] and sum(groups["integer"].values()) == n,
        "unequal number of problems by source or operations",
    )
    totals = Counter()
    for (_, k), count in groups["integer"].items():
        totals[str(k)] += count
    return dict(sorted(totals.items()))


def build(*, verify=False):
    tok = tokenizer()
    paths, seen, chosen, meta = calculate_selection(tok)
    n = len(chosen) // 2
    prior = len(seen)
    names = tuple(chain.from_iterable(NAMES.values()))
    if verify:
        guard = strict_guard()
        protected_index, _ = protected(tok)
        pools = {name: Corpus(name, directory=DATA) for name in names}
        ensure(
            all(len(pool) == n and pool.meta["sources"] == meta for pool in pools.values()),
            "pool provenance",
        )
    else:
        if any((DATA / key / "manifest.json").exists() for key in names):
            raise FileExistsError("extra pools already built")
        writers = {name: Writer(name, directory=DATA) for name in names}
    counts = Counter()
    groups = {k: Counter() for k in TYPES}
    diffs = Counter()
    varying = Counter()
    for shard, path in enumerate(paths):
        for row, item in enumerate(examples(path)):
            selected = chosen.get((shard, row))
            if selected is None:
                continue
            kind, k, key = selected
            reader = decimal_trace if kind == "decimal" else extract
            q, steps = reader(item["question"], item["code"])
            ensure(len(steps) == k and template(q) == key, "trace or prompt changed")
            has_float = any("." in step.expression for step in steps)
            ensure(has_float == (kind == "decimal"), "wrong quantity type")
            labels = versions(tok, q, steps)
            if verify:
                ensure(not guarded(guard, q), "protected anchor in prompt")
                for s in steps:
                    ensure(number(s.expression) == Fraction(s.result), "incorrect step")
                check_pair(tok, pools, counts[kind], labels, protected_index, seen, NAMES[kind])
            else:
                for name, (ids, start) in zip(NAMES[kind], labels, strict=True):
                    writers[name].add(ids, start)
            counts[kind] += 1
            diffs[kind] += int(labels[0] != labels[1])
            varying[kind] += sum("." in str(s.result) for s in steps)
            groups[kind][path.name, k] += 1
        print(path.name, dict(counts), flush=True)
    operations = validate(groups, n)
    if not verify:
        for writer in writers.values():
            writer.finish(meta)
        return
    ensure(len(seen) == prior + n * 2, "duplicate templates after tokenization")
    query = targets(tok)
    for dataset in pools.values():
        ensure(not exact_hits(dataset.raw, *query), "protected token match")
    receipt = dict(
        records_each=n,
        prior=prior,
        total_templates=len(seen),
        operations=operations,
        different_assistant=dict(diffs),
        decimal_results=dict(varying),
        sources={
            f: {str(k): groups["decimal"][f, k] for k in range(1, 8)} for f in (p.name for p in paths)
        },
        datasets={k: v.meta for k, v in pools.items()},
        exact_matches=0,
        near_matches=0,
    )
    if AUDIT.exists():
        ensure(receipt == read(AUDIT), "extra practice changed")
    else:
        write_json(AUDIT, receipt)
    print("verified", n, operations, dict(diffs), dict(varying), digest(AUDIT), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", action="store_true")
    build(**vars(ap.parse_args()))
