"""Prepare complementary math lessons from the previously screened integer and decimal examples."""

import argparse
from collections import Counter, defaultdict
from itertools import chain
import random

import numpy as np

from climb.audit import exact_hits
from climb.check_math import targets
from climb.decimal_pairs import AUDIT as ORIGINAL, NAMES
from climb.decimal_practice import files
from climb.fetch import ROOT, digest
from climb.instruction import Corpus, Writer
from climb.practice import DATA
from climb.prepare import tokenizer
from climb.runtime import write_json
from climb.verify import ensure, read


SEED = 78221
KINDS = ("integer", "decimal")
NAMES_OUT = ("tiny_mixed_a_plain", "tiny_mixed_b_plain")
AUDIT = ROOT / "audit" / "practice-mixed.json"


def assign(first, second):
    """Shuffle within each matched block. Alternate which side gets every odd leftover."""
    ensure(set(first) == set(second), "different task groups")
    rng = random.Random(SEED)
    sides = [[], []]
    odd = 0
    for key in sorted(first):
        aa, bb = list(first[key]), list(second[key])
        ensure(len(aa) == len(bb) > 0, "different task counts")
        rng.shuffle(aa)
        rng.shuffle(bb)
        for j, (a, b) in enumerate(zip(aa, bb, strict=True)):
            slot = (j + odd) % 2
            sides[slot].append(("integer", a))
            sides[1 - slot].append(("decimal", b))
        odd = (odd + len(aa)) % 2
    size = len(sides[0])
    ensure(size > 0 and size % 2 == 0, "cannot split evenly")
    for side in sides:
        ensure(Counter(k for k, _ in side) == {k: size // 2 for k in KINDS}, "incorrect ratio")
    for kind in KINDS:
        ids = sorted(i for k, i in chain(*sides) if k == kind)
        ensure(ids == list(range(size)), "duplicate or missing input")
    return sides


def groups(pool, tok, counts):
    """The original decimal builds append records in raw shard order, with one '=' per operation."""
    result = defaultdict(list)
    offset = 0
    for shard, frequencies in enumerate(counts):
        total = sum(frequencies.values())
        ensure(offset + total <= len(pool), "short source")
        for i in range(offset, offset + total):
            tokens, start = pool[i]
            count = tok.decode(tokens[start:].tolist(), skip_special_tokens=False).count("=")
            ensure(1 <= count <= 7, "unknown operation count")
            result[shard, count].append(i)
        ensure(
            all(len(result.get((shard, int(d)), [])) == n for d, n in frequencies.items()),
            "operation distribution changed",
        )
        offset += total
    ensure(offset == len(pool), "missing source rows")
    return result


def build(verify=False):
    original = read(ORIGINAL)
    ensure(original["near_matches"] == original["exact_matches"] == 0, "unscreened records")
    pools = {k: Corpus(NAMES[k][0], directory=DATA) for k in KINDS}
    paths = files()
    counts = [original["sources"][p.name] for p in paths]
    for pool in pools.values():
        ensure(original["datasets"][pool.name] == pool.meta, "changed training inputs")
        ensure(original["records_each"] == len(pool) == 262144, "wrong number of examples")
    tok = tokenizer()
    partitions = assign(*(groups(pools[k], tok, counts) for k in KINDS))
    source = dict(checked=digest(ORIGINAL), seed=SEED, examples=original["records_each"])
    if not verify:
        ensure(not any((DATA / key / "manifest.json").exists() for key in NAMES_OUT), "use --verify")
        for name, side in zip(NAMES_OUT, partitions, strict=True):
            writer = Writer(name, directory=DATA)
            for kind, i in side:
                ids, start = pools[kind][i]
                writer.add(ids, start)
            writer.finish(source)
        return

    query = targets(tok)
    data = {}
    for name, side in zip(NAMES_OUT, partitions, strict=True):
        dataset = Corpus(name, directory=DATA)
        ensure(len(dataset) == len(side) and dataset.meta["sources"] == source, "changed mixture")
        for j, (kind, i) in enumerate(side):
            ref, start = pools[kind][i]
            ids, boundary = dataset[j]
            ensure(start == boundary and np.array_equal(ids, ref), "example or prompt boundary changed")
        ensure(not exact_hits(dataset.raw, *query), "new prompt match after reordering")
        data[name] = dataset.meta
    for key in ("tokens", "labels", "records"):
        ensure(sum(d[key] for d in data.values()) == sum(p.meta[key] for p in pools.values()), key)
    result = dict(
        **source, each_kind=source["examples"] // 2, datasets=data, near_matches=0, exact_matches=0
    )
    if AUDIT.exists():
        ensure(result == read(AUDIT), "mixed receipts changed")
    else:
        write_json(AUDIT, result)
    print("verified", source["examples"], "examples per mixture", digest(AUDIT))


def check_runs(rows):
    """Verify the four completed fits against their screened pools before summarizing them."""
    names = ("h-integer", "h-decimal", "h-mixed-a", "h-mixed-b")
    sources = (NAMES["integer"][0], NAMES["decimal"][0], *NAMES_OUT)
    base = "equations*2,agreed,rephrased_equations,"
    controls = {"pools", "datasets", "order_sha256", "steps", "repetitions"}
    fixed = None
    ensure(len(rows) == len(names), "expected four math fits")
    for (summary, config), run, source in zip(rows, names, sources, strict=True):
        ensure(
            summary["name"] == run
            and summary["parent"] == "h-tiny-fresh"
            and config["lr"] == 0.00005
            and config["pools"] == base + source,
            "math comparison configuration",
        )
        settings = {k: v for k, v in config.items() if k not in controls}
        settings["shared"] = {k: v for k, v in config["datasets"].items() if k != source}
        if fixed is None:
            fixed = settings
        ensure(settings == fixed, "shared model, examples or execution changed")
    for key in ("labels", "inputs"):
        a, b, c, d = [item[key] for item, _ in rows]
        ensure(a + b == c + d, "complementary token budgets do not add up")


def study():
    from climb.lessons import lesson
    from climb.near_math import check_training_sets

    names = ("h-integer", "h-decimal", "h-mixed-a", "h-mixed-b")
    models = [lesson(n) for n in names]
    check_runs(models)
    check_training_sets(ROOT, {n: dict(kind="math") for n in names})
    for row, _ in models:
        print(
            row["name"],
            row["steps"],
            row["inputs"],
            row["labels"],
            round(row["seconds"], 1),
            round(row["text"], 5),
            round(row["gsm"] * 512),
            round(row["proxy"] * 1024),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    methods = parser.add_mutually_exclusive_group()
    methods.add_argument("--verify", action="store_true")
    methods.add_argument("--results", action="store_true")
    args = parser.parse_args()
    if args.results:
        study()
    else:
        build(args.verify)
