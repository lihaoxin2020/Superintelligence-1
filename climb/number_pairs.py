"""Build or reconstruct an unused set of TinyGSM pairs for the number-change diagnostic."""

import argparse
from collections import Counter, defaultdict
import json

import ahocorasick
import numpy as np
import xxhash

from climb.arithmetic_data import extract
from climb.audit import exact_hits
from climb.decimal_pairs import AUDIT as DECIMALS, NAMES as DECIMAL_NAMES, previous
from climb.equations import number
from climb.expand import strict_guard
from climb.fetch import ROOT, digest
from climb.instruction import Corpus, BASE
from climb.math_eval import chat_ids
from climb.near_math import protected, user_text
from climb.number_build import replacements
from climb.practice import DATA, examples, raw
from climb.practice_build import OUTPUT, EXTRA_OUTPUT, template, versions
from climb.prepare import tokenizer
from climb.runtime import write_json
from climb.verify import ensure, read

DIRECTORY = ROOT / "audit" / "numerals-dev"
PAIRS = DIRECTORY / "pairs.json"
AUDIT = DIRECTORY / "verified.json"
LIMITS = {1: 192, 2: 384, 3: 448}
SEED = 19147
STREAMS = (
    "quota-500000000-1337",
    "extended-2500000000-1337",
    "repeat-500000000-1337",
    "fresh-500000000-1337",
)


def omit_templates(tok):
    keys = previous(tok)
    reference = read(DECIMALS)
    for a, _ in DECIMAL_NAMES.values():
        data = Corpus(a, directory=DATA)
        ensure(data.meta == reference["datasets"][a], "changed additional pool")
        for i in range(len(data)):
            seq, n = data[i]
            keys.add(template(user_text(tok, seq[:n].tolist())))
    ensure(len(keys) == reference["total_templates"] == 1572864, "missing training templates")
    other = {}
    for file in sorted(BASE.glob("*/manifest.json")):
        data = Corpus(file.parent.name)
        other[data.name] = digest(file)
        for i in range(len(data)):
            seq, n = data[i]
            keys.add(template(user_text(tok, seq[:n].tolist())))
    return keys, other


def shortlist(files, blocked):
    """Stratified sample of candidates by an independent ranking of unused templates."""
    buckets = defaultdict(list)
    used = set()
    for sid, path in enumerate(files):
        rows = DATA / (path.stem + ".tsv")
        meta = read(rows.with_suffix(".json"))
        ensure(digest(rows) == meta["sha256"] and digest(path) == meta["source"], "scan changed")
        counts = Counter()
        with rows.open() as f:
            for line in f:
                r, n, hexkey = line.split()
                key = bytes.fromhex(hexkey)
                counts[n] += 1
                if key in blocked or key in used:
                    continue
                used.add(key)
                priority = xxhash.xxh3_64_intdigest(key, seed=SEED)
                buckets[min(int(n), 3)].append((priority, sid, int(r), int(n), key))
        ensure(dict(counts) == meta["eligible"], "candidate counts")
    return {
        (sid, r): (priority, steps, key)
        for k, limit in LIMITS.items()
        for priority, sid, r, steps, key in sorted(buckets[k])[: limit * 10]
    }


def take(items, limits):
    result = []
    for key, limit in sorted(limits.items()):
        pool = sorted((r for r in items if min(3, r["steps"]) == key), key=lambda r: r["rank"])
        ensure(len(pool) >= limit, "not enough unused pairs")
        result.extend(pool[:limit])
    ensure(len({r["key"] for r in result}) == len(result), "duplicate diagnostic template")
    return sorted(result, key=lambda r: r["rank"])


def items(data):
    return [(r[k], str(r[y])) for r in data for k, y in (("original", "answer"), ("variant", "new_answer"))]


def check_pairs(data, tok):
    """Validate both model inputs after tokenization, without using model outputs."""
    index, _ = protected(tok)
    digits = {tok.token_to_id(str(i)) for i in range(10)}
    for r in data:
        q, p = r["original"], r["variant"]
        a, b = chat_ids(tok, q), chat_ids(tok, p)
        ensure(r["answer"] != r["new_answer"] and len(a) == len(b) and a != b, "unchanged answer or shape")
        ensure(
            all(x == y or (x in digits and y in digits) for x, y in zip(a, b, strict=True)), "prompt change"
        )
        for ids in (a, b):
            decoded = user_text(tok, ids)
            ensure(
                not index.match(decoded) and template(decoded).hex() == r["key"],
                "overlap or template change",
            )


def scan(data, tok):
    """Check exact prompts in the training streams used by the longer scratch comparisons."""
    lookup = ahocorasick.Automaton()
    max_len = 0
    for i, (q, _) in enumerate(items(data)):
        full = tok.encode(q, add_special_tokens=False).ids
        for seq in (full, full[1:]):
            ensure(len(seq) >= 8, "short prompt")
            max_len = max(len(seq), max_len)
            key = "".join(map(chr, seq))
            lookup.add_word(key, lookup.get(key, []) + [i])
    lookup.make_automaton()
    hashes = {}
    for stream in STREAMS:
        raw_file = ROOT / "corpus" / stream / "train.u16"
        hashes[stream] = digest(raw_file)
        ensure(hashes[stream] == read(ROOT / "audit" / stream / "summary.json")["sha256"], "stream changed")
        matches = exact_hits(np.memmap(raw_file, dtype="<u2", mode="r"), lookup, max_len)
        ensure(not matches, "a diagnostic question was found in a pretraining file")
        print("checked", stream, flush=True)
    return hashes


def build(verify=False):
    if verify:
        ensure(PAIRS.exists(), "prepare pairs before verification")
    elif PAIRS.exists():
        raise FileExistsError("use --verify for existing questions")
    files = raw()
    tok = tokenizer()
    guard = strict_guard()
    blocked, hashes = omit_templates(tok)
    print("training templates", len(blocked), flush=True)
    keep = shortlist(files, blocked)
    pool = []
    digits = {tok.token_to_id(str(i)) for i in range(10)}
    for sid, path in enumerate(files):
        for r, record in enumerate(examples(path)):
            if (sid, r) not in keep:
                continue
            rank, steps, key = keep[sid, r]
            q, trace = extract(record["question"], record["code"])
            ensure(len(trace) == steps and template(q) == key and key not in blocked, "source drift")
            original = versions(tok, q, trace)
            alt = next(replacements(record, q, trace, tok, guard, original, digits), None)
            if alt is None:
                continue
            changed, _ = alt
            for step in trace + changed.steps:
                ensure(number(step.expression) == step.result, "incorrect calculation")
            pool.append(
                dict(
                    shard=sid,
                    row=r,
                    steps=steps,
                    key=key.hex(),
                    rank=rank,
                    original=q,
                    variant=changed.question,
                    answer=trace[-1].result,
                    new_answer=changed.steps[-1].result,
                )
            )
        print(path.name, len(pool), flush=True)
    selected = take(pool, LIMITS)
    meta = dict(
        seed=SEED,
        source=[digest(p) for p in (OUTPUT, EXTRA_OUTPUT, DECIMALS)],
        blocked=len(blocked),
        math=hashes,
        available=len(pool),
    )
    output = dict(meta=meta, examples=selected)
    check_pairs(selected, tok)
    if verify:
        ensure(output == read(PAIRS), "diagnostic items changed")
        streams = scan(selected, tok)
        proof = dict(
            hash=digest(PAIRS),
            streams=streams,
            pairs=len(selected),
            histogram=dict(sorted(Counter(str(r["steps"]) for r in selected).items())),
            blocked=len(blocked),
            exact=0,
        )
        if AUDIT.exists():
            ensure(read(AUDIT) == proof, "changed diagnostic receipt")
        else:
            write_json(AUDIT, proof)
        print("verified", json.dumps(proof), flush=True)
    else:
        DIRECTORY.mkdir(parents=True, exist_ok=True)
        write_json(PAIRS, output)
        print("saved", len(selected), "pairs", digest(PAIRS), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", action="store_true")
    build(ap.parse_args().verify)
