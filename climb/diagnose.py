"""Aggregate math generation diagnostics for development sets. Outputs stay local."""

import argparse
from collections import Counter
import json
import re

from climb.checkpoint import run_dir
from climb.fetch import ROOT, digest
from climb.math_extra import easy_checks
from climb.runtime import write_json
from climb.verify import ensure, read


def repeated(text):
    # This diagnostic uses words, numbers, LaTeX commands and punctuation as units.
    # An eight-unit span may be a formula, repeated language, or a mixture of the two.
    words = re.findall(r"\\[a-z]+|\d+|[a-z]+|[^\s]", text.lower())
    counts = Counter(tuple(words[j : j + 8]) for j in range(len(words) - 7))
    return max(counts.values(), default=0) >= 4


def stats(records, outputs):
    ensure(len(records) == len(outputs) > 0, "missing outputs")
    texts = {r["id"]: r["completion"] for r in outputs}
    ensure(set(texts) == set(range(len(records))), "invalid item order")
    result = Counter()
    for i, row in enumerate(records):
        ensure(row["id"] == i, "misaligned record")
        text = texts[i]
        checked, errors = easy_checks(text)
        rep = repeated(text)
        invalid = int(not row["valid"])
        result.update(
            n=1,
            correct=row["correct"],
            invalid=invalid,
            at_limit=row["at_limit"],
            repeated=int(rep),
            invalid_repeated=invalid * rep,
            checked_responses=int(checked > 0),
            equations=checked,
            flagged_equations=errors,
            flagged_responses=int(errors > 0),
            correct_but_flagged=row["correct"] * (errors > 0),
        )
    return dict(result)


def run(name):
    src = run_dir(name)
    record = {}
    for split, task in [("dev", "gsm8k-dev"), ("proxy", "openmath-proxy")]:
        folder = run_dir(f"{src.name}-math-{split}")
        summary = read(folder / "complete.json")
        ensure(summary["suite"] == split, "development splits only")
        responses = folder / f"{task}-outputs.jsonl"
        rows = read(folder / f"{task}.json")
        with responses.open() as f:
            result = stats(rows, [json.loads(line) for line in f])
        for k in ["n", "correct", "invalid", "at_limit"]:
            ensure(result[k] == summary["metrics"][task + "/" + k], "different evaluation summary")
        record[task] = dict(**result, model=summary["model"]["sha256"], outputs=digest(responses))
        print(name, task, result)
    ensure(len({r["model"] for r in record.values()}) == 1, "weights differ")
    folder = ROOT / "audit" / "math-development"
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / (name + ".json"), record)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="+")
    for name in parser.parse_args().model:
        run(name)
