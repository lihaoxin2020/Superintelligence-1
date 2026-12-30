"""Single-answer greedy math evaluation with the same chat format for every model."""
import argparse
import json
import random
import time

import numpy as np
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

from climb.checkpoint import load_model, run_dir
from climb.decode import Decoder
from climb.fetch import SOURCES, digest, paths, raw_path
from climb.prepare import rows
from climb.runtime import Journal, revision, write_json
from grpo import _has_think_format, _normalize_answer, extract_answer

SUFFIX = "\n\nPut your final answer inside \\boxed{}."
VERSION = "math-medium-1"
DEV_SIZE = 512
STOPS = (32000, 32007)


def chat_prompt(question, effort="medium"):
    return (
        f"<|system|>\nReasoning effort: {effort}<|end|>\n"
        f"<|user|>\n{question}{SUFFIX}<|end|>\n<|assistant|>\n"
    )


def chat_ids(tok, question, effort="medium"):
    return tok.encode(chat_prompt(question, effort), add_special_tokens=False).ids


def gsm_path(split):
    if split not in ("train", "dev", "test"):
        raise ValueError(split)
    stem = "test" if split == "test" else "train"
    return next(p for p in paths("gsm8k") if p.name.startswith(stem + "-"))


def gsm_rows(split):
    data = pq.read_table(gsm_path(split)).to_pylist()
    if split == "test":
        return data
    # Disjoint within this project's supervised training. The published model may have seen it.
    order = list(range(len(data)))
    random.Random(8190081).shuffle(order)
    selected = order[:DEV_SIZE] if split == "dev" else order[DEV_SIZE:]
    return [data[i] for i in selected]


def questions(task):
    if task == "openmath-proxy":
        from climb.math_proxy import items

        return items()
    if task == "math500":
        return [(e["problem"], _normalize_answer(e["answer"])) for e in rows("math500")]
    if task in ("gsm8k-dev", "gsm8k"):
        return [
            (e["question"], extract_answer(e["answer"]))
            for e in gsm_rows("dev" if task.endswith("dev") else "test")
        ]
    raise ValueError(task)


def answer_record(i, text, gold, length, limit):
    pred = extract_answer(text)
    if gold is None or gold == "":
        raise ValueError("invalid reference answer")
    return dict(
        id=i,
        correct=int(pred == gold),
        valid=int(bool(pred)),
        prediction=pred,
        length=length,
        at_limit=int(length == limit),
        think_and_boxed=int(_has_think_format(text)),
    )


@torch.inference_mode()
def generate_answers(model, tok, items, batch=128, budget=512, graph=True, dump=None):
    start = time.monotonic()
    max_prompt = model.cfg.max_seq_len - budget
    all_ids = [chat_ids(tok, q) for q, _ in items]
    if not all_ids or max_prompt < 1:
        raise ValueError("invalid batch or generation budget")
    truncated = sum(len(seq) > max_prompt for seq in all_ids)
    prompts = [seq[-max_prompt:] for seq in all_ids]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    capacity = max(map(len, prompts)) + budget
    size = min(batch, len(items))
    decoder = Decoder(model, size, capacity, graph=graph, temperature=0, stops=STOPS)
    records = [None] * len(items)
    for j in range(0, len(order), size):
        indices = order[j : j + size]
        results = decoder.generate([prompts[i] for i in indices], budget)
        for i, out in zip(indices, results, strict=True):
            text = tok.decode(out, skip_special_tokens=True)
            records[i] = answer_record(i, text, items[i][1], len(out), budget)
            if dump is not None:
                dump.write(json.dumps(dict(id=i, completion=text)) + "\n")
        if dump is not None:
            dump.flush()
    correct = np.asarray([r["correct"] for r in records])
    seconds = time.monotonic() - start
    total = sum(r["length"] for r in records)
    return records, dict(
        n=len(items),
        correct=int(correct.sum()),
        pass1=float(correct.mean()),
        se=float(correct.std(ddof=1) / np.sqrt(len(items))) if len(items) > 1 else 0.0,
        invalid=sum(1 - r["valid"] for r in records),
        at_limit=sum(r["at_limit"] for r in records),
        think_and_boxed=sum(r["think_and_boxed"] for r in records),
        truncated_prompts=truncated,
        avg_length=total / len(items),
        seconds=seconds,
        completion_tps=total / seconds,
    )


def by_calculations(records, references):
    """Count annotated calculations in the gold GSM8K rationale, only after scoring."""
    groups = {"0to2": [], "3to4": [], "5plus": []}
    for i, (row, ex) in enumerate(zip(records, references, strict=True)):
        if row["id"] != i:
            raise ValueError("unexpected GSM8K item order")
        n = ex["answer"].count("<<")
        key = "0to2" if n <= 2 else "3to4" if n <= 4 else "5plus"
        groups[key].append(row)
    result = {}
    for k, items in groups.items():
        if items:
            result[f"calc_{k}_n"] = len(items)
            result[f"calc_{k}_pass1"] = sum(r["correct"] for r in items) / len(items)
    return result


def run(a):
    tasks = {"dev": ("gsm8k-dev",), "proxy": ("openmath-proxy",), "test": ("gsm8k", "math500")}[a.suite]
    proxy = None
    if a.suite == "proxy":
        from climb.math_proxy import PROXY

        proxy = digest(PROXY)
    folder = run_dir(a.name or a.source + "-math-" + a.suite)
    model, info = load_model(a.source)
    model.bfloat16()
    tok = Tokenizer.from_file(str(raw_path("released") / "tokenizer.json"))
    if tuple(tok.token_to_id(t) for t in ("<|endoftext|>", "<|end|>")) != STOPS:
        raise ValueError("unexpected stop IDs")
    settings = dict(
        model=info,
        suite=a.suite,
        effort="medium",
        budget=a.budget,
        dtype="bfloat16",
        temperature=0,
        evaluator=VERSION,
        batch=a.batch,
        graph=a.graph,
        commit=revision(),
        tokenizer=SOURCES["released"]["rev"],
        gsm8k=digest(gsm_path(a.suite)) if a.suite != "proxy" else None,
        proxy=proxy,
        math500=digest(paths("math500")[0]) if a.suite == "test" else None,
    )
    journal = Journal(folder, settings, "math-eval", a.wandb, group="math-" + a.suite)
    metrics = {}
    try:
        for task in tasks:
            items = questions(task)
            if any(not gold for _, gold in items):
                raise ValueError("unparsed gold answer")
            with (folder / f"{task}-outputs.jsonl").open("w") as out:
                records, stats = generate_answers(model, tok, items, a.batch, a.budget, a.graph, dump=out)
            if task.startswith("gsm8k"):
                stats.update(by_calculations(records, gsm_rows(a.suite)))
            write_json(folder / f"{task}.json", records)
            result = {f"{task}/{k}": v for k, v in stats.items()}
            metrics.update(result)
            journal.log(result)
        write_json(folder / "complete.json", dict(metrics=metrics, **settings))
    except BaseException:
        journal.close(1)
        raise
    journal.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True)
    ap.add_argument("--suite", choices=("dev", "proxy", "test"), default="dev")
    ap.add_argument("--name")
    ap.add_argument("--budget", type=int, default=512)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--graph", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--wandb", choices=("online", "offline", "disabled"), default="online")
    run(ap.parse_args())
