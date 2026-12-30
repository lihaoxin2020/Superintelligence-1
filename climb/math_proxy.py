"""A secondary math development set drawn from a withheld suffix of OpenMathInstruct-2.

The released model might have seen these public data or the GSM8K training split.
No benchmark test scores are involved in creating this development set.
"""
import argparse
from collections import Counter
import json
import random
import re

import ahocorasick
import numpy as np
import pyarrow.parquet as pq
import xxhash

from climb.audit import exact_hits
from climb.fetch import ROOT, digest, paths
from climb.instruction import guarded, split_openmath
from climb.math_eval import gsm_rows
from climb.prepare import RESERVED, build_guard, normalize, rows, tokenizer
from climb.runtime import write_json
from grpo import _normalize_answer

PROXY = ROOT / "audit" / "openmath-proxy.json"
SIZE, SEED = 1024, 49521


def shape(text):
    """Drop punctuation and numeric values before comparing variants."""
    template = re.sub(r"\d+(?:[.,]\d+)*", " number ", normalize(text))
    return xxhash.xxh3_64_intdigest(" ".join(re.findall(r"\w+", template)).encode())


def suitable(item):
    if item["problem_source"] != "augmented_gsm8k":
        return None
    ex = split_openmath(item)
    if not ex:
        return None
    q, _, _ = ex
    if not 20 <= len(q.split()) <= 140 or any(t in q for t in (*RESERVED, "<think>", "</think>")):
        return None
    answer = _normalize_answer(item["expected_answer"])
    if not answer or not re.fullmatch(r"\d{1,6}", answer):
        return None
    return q, answer


def table(key, column):
    for file in paths(key):
        for batch in pq.ParquetFile(file).iter_batches(columns=[column], batch_size=1024):
            yield from batch.column(0).to_pylist()


def build():
    pool = ROOT / "corpus" / "pools" / "openmath2" / "manifest.json"
    metadata = json.loads(pool.read_text())
    used = metadata["documents"] + sum(metadata["dropped"].values())
    if used != 122_688 or metadata["spec"]["cap"] != 24:
        raise ValueError("unexpected pretraining pool, check the withheld boundary")
    # Exclude all official GSM8K questions, the complete SFT shard and every
    # question up to the last row processed in the pretraining pool.
    blocked = {
        shape(q)
        for key, column in (("gsm8k", "question"), ("math_sft", "problem"))
        for q in table(key, column)
    }
    guard = build_guard()
    candidates = []
    for i, item in enumerate(rows("openmath2")):
        if i < used:
            blocked.add(shape(item["problem"]))
            continue
        pair = suitable(item)
        if pair is None:
            continue
        q, a = pair
        key = shape(q)
        if key in blocked or guarded(guard, q):
            continue
        blocked.add(key)
        candidates.append([i, q, a])
    if len(candidates) < SIZE:
        raise ValueError(f"only {len(candidates)} candidates")
    chosen = random.Random(SEED).sample(candidates, SIZE)
    data = dict(
        version=1,
        seed=SEED,
        blocked_prefix=used,
        candidates=len(candidates),
        files={k: [digest(p) for p in paths(k)] for k in ("openmath2", "math_sft", "gsm8k")},
        items=chosen,
    )
    PROXY.parent.mkdir(exist_ok=True, parents=True)
    if PROXY.exists() and json.loads(PROXY.read_text()) != data:
        raise ValueError("would change the math development set")
    write_json(PROXY, data)
    print("eligible", len(candidates), "chosen", len(chosen), digest(PROXY), flush=True)


def items():
    data = json.loads(PROXY.read_text())
    questions = [(q, a) for i, q, a in data["items"] if i >= data["blocked_prefix"]]
    if (
        len(questions) != SIZE
        or len({shape(q) for q, _ in questions}) != SIZE
        or data["seed"] != SEED
        or data["blocked_prefix"] != 122_688
    ):
        raise ValueError("invalid proxy")
    return questions


def check():
    """Scan the exact packed streams and SFT inputs independently of row filtering."""
    text = {"proxy": [x[0] for x in items()], "gsm8k-dev": [r["question"] for r in gsm_rows("dev")]}
    machine = ahocorasick.Automaton()
    width = 0
    tok = tokenizer()
    for dataset, questions in text.items():
        for i, question in enumerate(questions):
            ids = tok.encode(question.strip(), add_special_tokens=False).ids
            for seq in (ids, ids[1:]):
                if len(seq) < 8:
                    raise ValueError("short prompt")
                pattern = "".join(map(chr, seq))
                machine.add_word(pattern, machine.get(pattern, []) + [(dataset, i)])
                width = max(width, len(seq))
    machine.make_automaton()
    streams = [
        p
        for p in sorted((ROOT / "corpus").glob("*-500000000-1337/train.u16"))
        if "-shuffled-" not in str(p)
    ]
    batches = sorted((ROOT / "instructions").glob("*/tokens.u16"))
    receipts = {}
    for path in batches + streams:
        raw = np.memmap(path, dtype="<u2", mode="r")
        hits = exact_hits(raw, machine, width, block=2**22)
        receipts[path.parent.name] = dict(sha256=digest(path), hits=hits)
        print(path.parent.name, dict(Counter(key for key, _ in hits)), flush=True)
    write_json(PROXY.with_name("proxy-overlap.json"), dict(proxy=digest(PROXY), receipts=receipts))
    if any(k == "proxy" for item in receipts.values() for k, _ in item["hits"]):
        raise ValueError("proxy question present in training data")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    build()
    if args.check:
        check()
