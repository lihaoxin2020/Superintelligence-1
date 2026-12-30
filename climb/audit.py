"""Summarize realized source shares and scan the final packed stream for exact prompt spans."""
import argparse
import csv
import json
from collections import defaultdict

import ahocorasick
import numpy as np
import pyarrow.parquet as pq

from climb.choices import SCIENCE, TEST, corpus_file
from climb.fetch import ROOT, digest, paths
from climb.mix import DATA, EOS, quotas
from climb.prepare import rows, tokenizer
from climb.runtime import write_json


def benchmark_prompts():
    for task in TEST:
        field = {"winogrande": "sentence", "hellaswag": "ctx", "piqa": "goal"}.get(task, "question")
        for split in ["validation", "test"] if task in SCIENCE else ["validation"]:
            prompts = pq.read_table(corpus_file(task, split), columns=[field]).column(0).to_pylist()
            yield task, split, prompts
    gsm = next(p for p in paths("gsm8k") if p.name.startswith("test-"))
    yield "gsm8k", "test", pq.read_table(gsm, columns=["question"]).column(0).to_pylist()
    yield "math500", "test", [r["problem"] for r in rows("math500")]


def index_prompts(tok):
    # Each token maps to one Unicode scalar. Keep all equivalent prompt IDs.
    index = defaultdict(list)
    for task, split, prompts in benchmark_prompts():
        for i, prompt in enumerate(prompts):
            ids = tok.encode(prompt.strip(), add_special_tokens=False).ids
            if ids:
                index["".join(map(chr, ids))].append((task, split, i, len(ids)))
    machine = ahocorasick.Automaton()
    for key, refs in index.items():
        machine.add_word(key, refs)
    machine.make_automaton()
    return machine, max(map(len, index))


def exact_hits(buf, machine, max_size, block=2**20):
    hits = set()
    for start in range(0, len(buf), block):
        segment = buf[max(0, start - max_size + 1) : start + block]
        string = segment.astype("<u4").tobytes().decode("utf-32-le")
        for _, refs in machine.iter(string):
            hits.update(refs)
    return sorted(hits)


def summarize(manifest):
    parts = manifest["phases"]
    n = manifest["total_tokens"]
    result = []
    for name, meta in manifest["pools"].items():
        target = sum(quotas(p["weights"], p["tokens"]).get(name, 0) for p in parts)
        docs = sum(p["documents"].get(name, 0) for p in parts)
        used = sum(p["realized"].get(name, 0) for p in parts)
        result.append(
            dict(
                source=name,
                documents=docs,
                tokens=used,
                target=target,
                requested_pct=round(100 * target / n, 6),
                actual_pct=round(100 * used / n, 6),
                average_doc_tokens=round(used / docs, 2) if docs else 0,
                pool_mean=round(meta["tokens"] / meta["documents"], 2),
                **{f"phase{i+1}": p["realized"].get(name, 0) for i, p in enumerate(parts)},
            )
        )
    if sum(x["tokens"] for x in result) != n:
        raise ValueError("Bad token total")
    return result


def audit(recipe, n, seed, index):
    src = DATA / f"{recipe}-{n}-{seed}"
    manifest = json.loads((src / "manifest.json").read_text())
    if digest(src / "train.u16") != manifest["sha256"]:
        raise ValueError("stream digest changed")
    buf = np.memmap(src / "train.u16", mode="r", dtype="<u2")
    stats = summarize(manifest)
    docs = sum(x["documents"] for x in stats)
    if len(buf) != n + 1 or np.count_nonzero(buf[:-1] == EOS) != docs:
        raise ValueError("Document count does not match on-disk tokens")
    report = ROOT / "audit" / src.name
    report.mkdir(exist_ok=True, parents=True)
    with (report / "shares.csv").open("w", newline="") as f:
        table = csv.DictWriter(f, fieldnames=list(stats[0]))
        table.writeheader()
        table.writerows(stats)
    total_variation = sum(abs(row["target"] - row["tokens"]) for row in stats) / n / 2
    record = dict(
        recipe=recipe,
        tokens=n,
        labels=n - docs,
        documents=docs,
        sha256=manifest["sha256"],
        total_variation=total_variation,
    )
    if index is not None:
        matches = exact_hits(buf[:-1], *index)
        write_json(report / "matches.json", matches)
        counts = defaultdict(int)
        for task, split, _, size in matches:
            counts[task + "/" + split + ("/short" if size < 13 else "/long")] += 1
        record.update(full_prompt_matches=dict(counts))
    write_json(report / "summary.json", record)
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("recipes", nargs="+")
    ap.add_argument("--tokens", type=int, default=500_000_000)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--skip-scan", action="store_true")
    args = ap.parse_args()
    targets = None if args.skip_scan else index_prompts(tokenizer())
    for name in args.recipes:
        audit(name, args.tokens, args.seed, targets)
