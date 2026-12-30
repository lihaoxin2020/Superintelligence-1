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
from climb.practice import ADDITIONAL, DATA, LIMITS, MORE, SPEC, examples, pick, raw
from climb.prepare import tokenizer
from climb.runtime import write_json
from climb.verify import ensure, read

NAMES = ("tiny_plain", "tiny_named")
OUTPUT = ROOT / "audit" / "practice.json"
EXTRA_NAMES = ("tiny_more_plain", "tiny_more_named")
EXTRA_OUTPUT = ROOT / "audit" / "practice-extra.json"


def template(text):
    return xxhash.xxh3_128_digest(" ".join(words(text)).encode())


def exclusions(tok):
    """Require a verified, unchanged first set and fingerprint its decoded questions."""
    record = read(OUTPUT)
    seen = set()
    for key in NAMES:
        data = Corpus(key, directory=DATA)
        ensure(data.meta == record["datasets"][key], "first cohort changed")
        ensure(len(data) == sum(LIMITS.values()), "first cohort size")
        if key == NAMES[0]:
            for i in range(len(data)):
                ids, start = data[i]
                seen.add(template(user_text(tok, ids[:start].tolist())))
    ensure(len(seen) == sum(LIMITS.values()), "first cohort contains duplicate templates")
    return seen


def versions(tok, question, steps):
    data = []
    for named in (False, True):
        reasoning, result = answer(steps, named=named)
        data.append(encode_chat(tok, question, reasoning, result, effort="medium"))
    (a, left), (b, right) = data
    ensure(left == right and a[:left] == b[:right], "different user prompts")
    return data


def check_pair(tok, datasets, position, expected, index, seen, names=NAMES):
    for name, (ids, start) in zip(names, expected, strict=True):
        seq, offset = datasets[name][position]
        ensure(start == offset and ids == seq.tolist(), "token replay mismatch")
    inputs, limit = datasets[names[0]][position]
    decoded = user_text(tok, inputs[:limit].tolist())
    ensure(not index.match(decoded), "protected prompt in new supervision")
    key = template(decoded)
    ensure(key not in seen, "duplicate prompt after tokenization")
    seen.add(key)


def build(verify=False, *, extra=False):
    files = raw(extra=extra)
    tok = tokenizer()
    names, output, spec, limits = (
        (EXTRA_NAMES, EXTRA_OUTPUT, ADDITIONAL, MORE) if extra else (NAMES, OUTPUT, SPEC, LIMITS)
    )
    seen = exclusions(tok) if extra else set()
    previous = len(seen)
    chosen = pick(files, limits, blocked=(key.hex() for key in seen))
    meta = {"data": spec["hashes"], "eligible": [digest(DATA / (p.stem + ".tsv")) for p in files]}
    if extra:
        meta["exclude"] = digest(OUTPUT)
    count = changed = 0
    totals = Counter()
    by_source = Counter()
    if verify:
        guard = strict_guard()
        index, _ = protected(tok)
        datasets = {k: Corpus(k, directory=DATA) for k in names}
        for data in datasets.values():
            ensure(len(data) == len(chosen) and data.meta["sources"] == meta, "practice sources")
    else:
        if any((DATA / key / "manifest.json").exists() for key in names):
            raise FileExistsError("pools already prepared, use --verify")
        writers = {k: Writer(k, directory=DATA) for k in names}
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
                check_pair(tok, datasets, count, data, index, seen, names)
            else:
                for name, (sequence, start) in zip(names, data, strict=True):
                    writers[name].add(sequence, start)
            count += 1
            changed += data[0] != data[1]
            totals[len(steps)] += 1
            by_source[path.name] += 1
        print(path.name, count, changed, dict(totals), flush=True)
    ensure(count == sum(limits.values()), "incomplete lesson selection")
    for group, expected in limits.items():
        ensure(sum(n for k, n in totals.items() if min(k, 3) == group) == expected, "operation mix")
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
    ensure(len(seen) == previous + count, "unique templates")
    if extra:
        report.update(prior_templates=previous, combined_templates=len(seen))
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        ensure(read(output) == report, "practice receipt changed")
    else:
        write_json(output, report)
    print("verified", count, len(seen), "distinct templates", digest(output), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--extra", action="store_true")
    args = parser.parse_args()
    build(args.verify, extra=args.extra)
