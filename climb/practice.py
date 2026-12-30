"""Filter static integer examples, then build two pools with identical questions."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import xxhash

from climb.arithmetic_data import Reject, extract
from climb.expand import strict_guard
from climb.fetch import ROOT, SOURCES, digest, fetch, paths
from climb.instruction import guarded
from climb.near_math import protected, words
from climb.prepare import tokenizer
from climb.runtime import write_json
from climb.verify import ensure, read

DATA = ROOT / "practice"
SPEC = read(Path(__file__).with_name("tinygsm.json"))
LIMITS = {1: 49152, 2: 98304, 3: 114688}
ADDITIONAL = read(Path(__file__).with_name("tinygsm_extra.json"))
MORE = {k: 3 * v for k, v in LIMITS.items()}


def raw(download=False, *, extra=False):
    spec = ADDITIONAL if extra else SPEC
    if extra:
        ensure(all(spec[k] == SPEC[k] for k in ("repo", "rev")), "changed dataset")
        ensure(not set(spec["files"]).intersection(SPEC["files"]), "repeated shards")
    SOURCES["tinygsm"] = spec
    files = paths("tinygsm")
    for f, name, sha in zip(files, spec["files"], spec["hashes"], strict=True):
        if download:
            fetch("tinygsm", name)
        ensure(digest(f) == sha, "changed TinyGSM file")
    return files


def examples(path):
    for batch in pq.ParquetFile(path).iter_batches(2048, columns=["question", "code"], use_threads=False):
        yield from batch.to_pylist()


def candidates(path, *, extractor=extract, directory=DATA):
    """Store row indices and numerical fingerprints, without copying questions or code."""
    guard = strict_guard()
    index, _ = protected(tokenizer())
    counts = Counter()
    kept = Counter()
    rows = 0
    target = directory / (path.stem + ".tsv")
    temporary = target.with_suffix(".partial")
    with temporary.open("w") as file:
        for i, item in enumerate(examples(path)):
            rows += 1
            try:
                q, steps = extractor(item["question"], item["code"])
            except Reject as exc:
                counts[str(exc)] += 1
                continue
            if guarded(guard, q):
                counts["anchor"] += 1
                continue
            if index.match(q):
                counts["similar question"] += 1
                continue
            template = xxhash.xxh3_128_hexdigest(" ".join(words(q)).encode())
            print(i, len(steps), template, file=file, sep="\t")
            kept[len(steps)] += 1
    temporary.replace(target)
    ensure(rows == sum(kept.values()) + sum(counts.values()), "incomplete source scan")
    result = dict(
        rows=rows, eligible=dict(kept), excluded=dict(counts), sha256=digest(target), source=digest(path)
    )
    write_json(target.with_suffix(".json"), result)
    print(path.name, rows, sum(kept.values()), dict(kept), dict(counts), flush=True)
    return result


def scan(workers, download=False, *, extra=False):
    DATA.mkdir(exist_ok=True, parents=True)
    files = raw(download, extra=extra)
    ensure(1 <= workers <= len(files), "worker count")
    with ProcessPoolExecutor(workers) as pool:
        scans = list(pool.map(candidates, files))
    print(
        "total", sum(v["rows"] for v in scans), "eligible", sum(sum(v["eligible"].values()) for v in scans)
    )


def pick(files, limits=None, *, blocked=()):
    limits = limits or LIMITS
    chosen = set(blocked)
    bins = {k: [] for k in limits}
    before = Counter()
    for shard, path in enumerate(files):
        target = DATA / (path.stem + ".tsv")
        meta = read(target.with_suffix(".json"))
        ensure(
            meta["sha256"] == digest(target) and meta["source"] == digest(path), "source or scan changed"
        )
        counts = Counter()
        with target.open() as fp:
            for row in fp:
                number, length, template = row.split()
                length = int(length)
                counts[str(length)] += 1
                group = min(length, 3)
                before[group] += 1
                if template in chosen:
                    continue
                chosen.add(template)
                rank = xxhash.xxh3_64_intdigest(template.encode(), seed=24409)
                bins[group].append((rank, shard, int(number), length))
        ensure(dict(counts) == meta["eligible"], "filter count mismatch")
    picked = {}
    print("before", dict(before), "deduplicated", {k: len(v) for k, v in bins.items()})
    for group, limit in limits.items():
        ensure(len(bins[group]) >= limit, f"insufficient questions with length group {group}")
        for _, shard, number, length in sorted(bins[group])[:limit]:
            picked[shard, number] = length
    ensure(len(picked) == sum(limits.values()), "repeated record")
    return picked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("scan", "select"))
    parser.add_argument("--extra", action="store_true", help="Scan the other thirteen shards")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.action == "scan":
        scan(args.workers, args.fetch, extra=args.extra)
    elif args.extra:
        parser.error("use climb.practice_build --extra for selection with prior template exclusions")
    else:
        print("selected", len(pick(raw())))
