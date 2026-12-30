"""Build or replay two prompt-matched versions of the static TinyGSM lessons."""

import argparse
from collections import Counter

import xxhash

from climb.arithmetic_data import answer, extract
from climb.audit import exact_hits
from climb.check_math import targets
from climb.equations import number
from climb.expand import strict_guard
from climb.fetch import ROOT, digest
from climb.instruction import Corpus, Writer, encode_chat, guarded
from climb.near_math import protected, user_text, words
from climb.practice import DATA, LIMITS, SPEC, examples, pick, raw
from climb.prepare import tokenizer
from climb.runtime import write_json
from climb.verify import ensure, read

NAMES = ("tiny_plain", "tiny_named")
OUTPUT = ROOT / "audit" / "practice.json"


def versions(tok, question, steps):
    data = []
    for named in (False, True):
        reasoning, result = answer(steps, named=named)
        data.append(encode_chat(tok, question, reasoning, result, effort="medium"))
    (a, left), (b, right) = data
    ensure(left == right and a[:left] == b[:right], "different user prompts")
    return data


def check_pair(tok, datasets, position, expected, index, seen):
    for name, (ids, start) in zip(NAMES, expected, strict=True):
        seq, offset = datasets[name][position]
        ensure(start == offset and ids == seq.tolist(), "token replay mismatch")
    inputs, limit = datasets[NAMES[0]][position]
    decoded = user_text(tok, inputs[:limit].tolist())
    ensure(not index.match(decoded), "protected prompt in new supervision")
    key = xxhash.xxh3_128_digest(" ".join(words(decoded)).encode())
    ensure(key not in seen, "duplicate prompt after tokenization")
    seen.add(key)


def build(verify=False):
    files = raw()
    chosen = pick(files)
    tok = tokenizer()
    meta = {"data": SPEC["hashes"], "eligible": [digest(DATA / (p.stem + ".tsv")) for p in files]}
    count = changed = 0
    totals = Counter()
    by_source = Counter()
    if verify:
        guard = strict_guard()
        index, _ = protected(tok)
        seen = set()
        datasets = {k: Corpus(k, directory=DATA) for k in NAMES}
        for data in datasets.values():
            ensure(len(data) == len(chosen) and data.meta["sources"] == meta, "practice sources")
    else:
        if any((DATA / key / "manifest.json").exists() for key in NAMES):
            raise FileExistsError("pools already prepared, use --verify")
        writers = {k: Writer(k, directory=DATA) for k in NAMES}
    for shard, path in enumerate(files):
        for row, record in enumerate(examples(path)):
            n = chosen.get((shard, row))
            if n is None:
                continue
            q, steps = extract(record["question"], record["code"])
            ensure(len(steps) == n, "changed trace")
            data = versions(tok, q, steps)
            if verify:
                ensure(not guarded(guard, q), "overlapping prompt")
                for step in steps:
                    ensure(number(step.expression) == step.result, "incorrect equation")
                check_pair(tok, datasets, count, data, index, seen)
            else:
                for name, (sequence, start) in zip(NAMES, data, strict=True):
                    writers[name].add(sequence, start)
            count += 1
            changed += data[0] != data[1]
            totals[len(steps)] += 1
            by_source[path.name] += 1
        print(path.name, count, changed, dict(totals), flush=True)
    ensure(count == sum(LIMITS.values()), "incomplete lesson selection")
    if not verify:
        for writer in writers.values():
            writer.finish(meta)
        return
    query = targets(tok)
    for name, dataset in datasets.items():
        ensure(not exact_hits(dataset.raw, *query), f"protected match in {name}")
    report = dict(
        records=count,
        different_assistant=changed,
        operations={str(k): v for k, v in sorted(totals.items())},
        sources=dict(by_source),
        datasets={k: data.meta for k, data in datasets.items()},
        near_matches=0,
        exact_matches=0,
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT.exists():
        ensure(read(OUTPUT) == report, "practice receipt changed")
    else:
        write_json(OUTPUT, report)
    print("verified", count, len(seen), "distinct templates", digest(OUTPUT), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    build(parser.parse_args().verify)
