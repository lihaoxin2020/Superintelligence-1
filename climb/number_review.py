"""Blindly review a reproducible sample of changed arithmetic questions. No outputs affect training."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re

from climb.fetch import ROOT, digest
from climb.instruction import Corpus
from climb.number_build import ALTERNATES
from climb.practice import DATA
from climb.prepare import tokenizer
from climb.runtime import write_json
from climb.verify import ensure
from grpo import extract_answer

SEED = 92035
SIZE = 64


def select(data):
    """Sample changed copies and mask which quantity came from the original."""
    rng = random.Random(SEED)
    picks = []
    source, *others = data
    candidates = list(range(len(source) * len(others)))
    rng.shuffle(candidates)
    seen = set()
    for j in candidates:
        v, i = divmod(j, len(source))
        if i in seen:
            continue
        x, n = source[i]
        y, m = others[v][i]
        ensure(n == m and len(x) == len(y), "misaligned examples")
        if (x[:n] != y[:n]).any():
            seen.add(i)
            picks.append((v + 1, i, rng.randrange(2)))
            if len(picks) == SIZE:
                return picks
    raise ValueError("need more distinct pairs")


def join(left, right):
    xs = re.split(r"([0-9]+)", left)
    ys = re.split(r"([0-9]+)", right)
    diff = [(x, y) for x, y in zip(xs, ys, strict=True) if x != y]
    ensure(len(diff) == 1 and all(v.isdigit() for v in diff[0]), "expected one number replacement")
    return "".join(x if x == y else "[" + x + " | " + y + "]" for x, y in zip(xs, ys, strict=True))


def review(answers):
    tok = tokenizer()
    data = [Corpus(k, directory=DATA) for k in ["tiny_plain", *(p[0] for p in ALTERNATES)]]
    counts = Counter()
    results = []
    if answers:
        records = json.loads(answers.read_text())
        ensure(len(records) == SIZE, "incomplete review")
    for item, (version, index, flip) in enumerate(select(data)):
        samples = [data[0][index], data[version][index]]
        if flip:
            samples.reverse()
        if not answers:
            prompts = [
                tok.decode(seq[:n].tolist(), skip_special_tokens=False)
                .partition("<|user|>")[2]
                .partition("Put your final answer")[0]
                .strip()
                for seq, n in samples
            ]
            print(item + 1, join(*prompts))
            continue
        supplied = records[item]
        ensure(
            len(supplied) == 2 and all(v is None or type(v) in (int, float) for v in supplied),
            "answer format",
        )
        statuses = []
        for (seq, n), value in zip(samples, supplied, strict=True):
            label = extract_answer(tok.decode(seq[n:].tolist(), skip_special_tokens=True))
            ensure(label.isdigit(), "noninteger answer")
            statuses.append("unclear" if value is None else "agree" if value == int(label) else "different")
        if flip:
            statuses.reverse()
        counts[tuple(statuses)] += 1
        results.append(dict(version=version, index=index, flip=flip, status=statuses))
    if answers:
        proof = dict(
            seed=SEED,
            n=SIZE,
            review=digest(answers),
            results=results,
            inputs={v.name: v.meta["digests"] for v in data},
        )
        print(counts)
        write_json(ROOT / "audit" / "number-review.json", proof)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers", type=Path)
    review(parser.parse_args().answers)
