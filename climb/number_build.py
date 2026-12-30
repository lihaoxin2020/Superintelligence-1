"""Prepare size-matched arithmetic variants or replay their exact ordered token streams."""

import argparse
from collections import Counter

import xxhash

from climb.arithmetic_data import extract
from climb.audit import exact_hits
from climb.check_math import targets
from climb.equations import number
from climb.expand import strict_guard
from climb.fetch import ROOT, digest
from climb.instruction import Corpus, Writer, guarded
from climb.near_math import protected, user_text
from climb.number_swap import candidates, digit_aligned
from climb.practice import DATA, examples, pick, raw
from climb.practice_build import OUTPUT, NAMES, template, versions
from climb.prepare import tokenizer
from climb.runtime import write_json
from climb.verify import ensure, read

AUDIT = ROOT / "audit" / "practice-numbers.json"
SEED = 34513
ALTERNATES = tuple(tuple(f"tiny_number{i}_{style}" for style in ("plain", "named")) for i in (1, 2, 3))
NAMES_ALL = tuple(name for pair in ALTERNATES for name in pair)


def replacements(record, q, steps, tok, guard, base, digits):
    """Reject the entire candidate if either style changes the length or a non-digit ID."""
    seed = xxhash.xxh3_64_intdigest(template(q), seed=SEED)
    for change in candidates(q, record["code"], steps, seed, raw_question=record["question"]):
        if guarded(guard, change.question):
            continue
        proposed = versions(tok, change.question, change.steps)
        if all(
            x == y and a[:x] != b[:y] and a[x:] != b[y:] and digit_aligned(a, b, digits)
            for (a, x), (b, y) in zip(base, proposed, strict=True)
        ):
            yield change, proposed


def from_stored(datasets, names, i):
    result = []
    for name in names:
        seq, prompt = datasets[name][i]
        result.append((seq.tolist(), prompt))
    return result


def check(datasets, names, i, tok, index, original, steps, expected):
    actual = from_stored(datasets, names, i)
    ensure(actual == expected, "practice token mismatch")
    (a, i1), (b, i2) = actual
    ensure(i1 == i2 and a[:i1] == b[:i2], "the question changed between styles")
    decoded = user_text(tok, a[:i1])
    ensure(template(decoded) == original and not index.match(decoded), "template drift or protected prompt")
    for step in steps:
        ensure(number(step.expression) == step.result, "arithmetic disagreement")


def build(verify=False):
    files = raw()
    chosen = pick(files)
    original = read(OUTPUT)
    base = {k: Corpus(k, directory=DATA) for k in NAMES}
    ensure(
        len(chosen) == original["records"] == 262144
        and all(v.meta == original["datasets"][k] for k, v in base.items()),
        "changed base pool",
    )
    spec = dict(
        seed=SEED,
        previous=digest(OUTPUT),
        data=[digest(p) for p in files],
        selected=[digest(DATA / (p.stem + ".tsv")) for p in files],
    )
    tok, guard = tokenizer(), strict_guard()
    digits = {tok.token_to_id(str(i)) for i in range(10)}
    ensure(None not in digits and len(digits) == 10, "individual digits required")
    if verify:
        data = {name: Corpus(name, directory=DATA) for name in NAMES_ALL}
        index, _ = protected(tok)
        for k, v in data.items():
            ensure(len(v) == len(chosen) and v.meta["sources"] == spec, "wrong inputs")
            origin = base[NAMES[int(k.endswith("_named"))]]
            ensure(
                all(
                    v.meta["digests"][f] == origin.meta["digests"][f]
                    for f in ("prompts.u16", "offsets.u64")
                ),
                "changed boundaries or label counts",
            )
    else:
        if any((DATA / k / "manifest.json").exists() for k in NAMES_ALL):
            raise FileExistsError("use --verify to replay prepared data")
        writers = {k: Writer(k, directory=DATA) for k in NAMES_ALL}
    totals = Counter()
    lengths = Counter()
    operations = Counter()
    n = 0
    for j, path in enumerate(files):
        for row, record in enumerate(examples(path)):
            if (j, row) not in chosen:
                continue
            q, steps = extract(record["question"], record["code"])
            ensure(len(steps) == chosen[j, row], "wrong operation count")
            old = from_stored(base, NAMES, n)
            if verify:
                ensure(old == versions(tok, q, steps), "wrong base prompt or trace")
            variants = list(replacements(record, q, steps, tok, guard, old, digits))
            totals[len(variants)] += 1
            operations[len(steps)] += len(variants)
            for pos, names in enumerate(ALTERNATES):
                if pos < len(variants):
                    alt, lesson = variants[pos]
                    lengths[len(str(alt.old))] += 1
                else:
                    lesson = old
                if verify:
                    if pos < len(variants):
                        check(data, names, n, tok, index, template(q), alt.steps, lesson)
                    else:
                        ensure(from_stored(data, names, n) == old, "wrong repeated copy")
                else:
                    for name, (tokens, start) in zip(names, lesson, strict=True):
                        writers[name].add(tokens, start)
            n += 1
            if n % 16384 == 0:
                print(n, dict(totals), sum(lengths.values()), flush=True)
    ensure(n == len(chosen) and sum(totals.values()) == n, "missing lessons")
    if not verify:
        for writer in writers.values():
            writer.finish(spec)
        return
    query = targets(tok)
    for k, v in data.items():
        ensure(not exact_hits(v.raw, *query), f"exact prompt overlap in {k}")
    changed = sum(lengths.values())
    ensure(changed == sum(k * v for k, v in totals.items()) == sum(operations.values()), "counter mismatch")
    record = dict(
        original=n,
        slots=3 * n,
        changed=changed,
        eligible=4 * changed >= 3 * n,
        variants={str(k): v for k, v in sorted(totals.items())},
        widths={str(k): v for k, v in sorted(lengths.items())},
        steps={str(k): v for k, v in sorted(operations.items())},
        exact_matches=0,
        near_matches=0,
        datasets={k: v.meta for k, v in data.items()},
    )
    if AUDIT.exists():
        ensure(read(AUDIT) == record, "changed number receipt")
    else:
        write_json(AUDIT, record)
    print({k: v for k, v in record.items() if k != "datasets"}, digest(AUDIT))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", action="store_true")
    build(ap.parse_args().verify)
