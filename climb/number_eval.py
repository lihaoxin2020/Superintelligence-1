"""Greedy diagnostic on matched TinyGSM problems. Separate from development selection."""

import argparse
import itertools
import json

import numpy as np
from tokenizers import Tokenizer

from climb.checkpoint import load_model, run_dir
from climb.fetch import ROOT, digest, raw_path
from climb.math_eval import STOPS, VERSION, generate_answers
from climb.number_pairs import AUDIT, PAIRS, DIRECTORY, items, check_pairs
from climb.paired import interval
from climb.runtime import Journal, revision, write_json
from climb.verify import ensure, read
from climb.verify_eval import check_remote, score_generated

NAMES = ("h-tiny-repeat", "h-tiny-numbers", "h-tiny-fresh")
SEED = 98019
REPS = 20000
KEYS = ("original", "variant", "both", "parseable", "same")


def flags(records):
    ensure(len(records) > 0 and len(records) % 2 == 0, "need paired answers")
    out = []
    for a, b in zip(records[::2], records[1::2], strict=True):
        ensure((a["id"], b["id"]) == (2 * len(out), 2 * len(out) + 1), "answer order")
        parseable = a["valid"] and b["valid"]
        same = parseable and a["prediction"] == b["prediction"]
        both = a["correct"] and b["correct"]
        ensure(not both or (parseable and not same), "incompatible pair")
        out.append((a["correct"], b["correct"], both, parseable, same))
    return np.asarray(out, dtype=np.int32)


def aggregate(counts, n):
    # Report equality among pairs where both predictions are parseable.
    # Never count a pair of missing answers as an unchanged answer.
    ensure(n > 0 and np.all(counts[..., 3] > 0), "no valid answer pairs")
    ratios = counts / n
    ratios[..., 4] = counts[..., 4] / counts[..., 3]
    return ratios


def metrics(rows):
    values = flags(rows)
    totals = values.sum(0)
    fractions = aggregate(totals, len(values))
    counts = {"pairs/n": len(values)}
    for i, key in enumerate(KEYS):
        counts[f"pairs/{key}_n"] = int(totals[i])
        counts[f"pairs/{key}"] = float(fractions[i])
    return counts


def paired(left, right, *, seed=SEED, reps=REPS):
    # The resampling unit is a whole original/changed pair. Collapse the
    # identical joint outcomes of the two models without changing the draws.
    ensure(left.shape == right.shape and left.shape[1] == len(KEYS), "unmatched pairs")
    n = len(left)
    patterns, freq = np.unique(np.column_stack((left, right)), axis=0, return_counts=True)
    draws = np.random.default_rng(seed).multinomial(n, freq / n, size=reps)
    positions = np.vstack((freq, draws)) @ patterns
    a, b = np.hsplit(positions, 2)
    delta = aggregate(b, n) - aggregate(a, n)
    return {k: interval(delta[1:, j], delta[0, j]) for j, k in enumerate(KEYS)}


def settings(name):
    pair = read(AUDIT)
    ensure(pair["hash"] == digest(PAIRS) and pair["pairs"] == 1024, "unverified questions")
    train = read(ROOT / "audit" / "runs" / (name + "-online.json"))
    folder = run_dir(name)
    ensure(
        train["sha256"] == read(folder / "complete.json")["checkpoint_sha256"]
        and train["metrics"] == digest(folder / "metrics.jsonl")
        and train["metadata"] == digest(folder / "run.json"),
        "unverified model",
    )
    values = read(PAIRS)["examples"]
    ensure(len(values) == pair["pairs"], "pair count")
    cfg = dict(
        name=name,
        checkpoint=train["sha256"],
        audited=digest(AUDIT),
        task="numerals-1",
        decoder=VERSION,
        temperature=0,
        budget=512,
        batch=128,
        precision="bf16",
        tokenizer=digest(raw_path("released") / "tokenizer.json"),
    )
    return cfg, values


def evaluate(name):
    folder = run_dir(name + "-numerals")
    ensure(not (folder / "run.json").exists(), "diagnostic already exists")
    cfg, values = settings(name)
    tok = Tokenizer.from_file(str(raw_path("released") / "tokenizer.json"))
    check_pairs(values, tok)
    ensure(tuple(tok.token_to_id(t) for t in ("<|endoftext|>", "<|end|>")) == STOPS, "end tokens")
    model, source = load_model(name)
    ensure(source["sha256"] == cfg["checkpoint"], "wrong weights")
    tracker = Journal(folder, cfg, "diagnostic", group="arithmetic")
    try:
        with (folder / "outputs.jsonl").open("w") as file:
            rows, stats = generate_answers(
                model.bfloat16(), tok, items(values), cfg["batch"], cfg["budget"], True, file
            )
        ensure(stats["truncated_prompts"] == 0, "truncated prompts")
        out = metrics(rows)
        write_json(folder / "answers.json", rows)
        tracker.log(out)
        write_json(
            folder / "complete.json",
            dict(
                config=cfg,
                result=out,
                commit=revision(),
                seconds=stats["seconds"],
                predictions=digest(folder / "answers.json"),
                outputs=digest(folder / "outputs.jsonl"),
            ),
        )
    except BaseException:
        tracker.close(1)
        raise
    tracker.close()


def verify(name):
    folder = run_dir(name + "-numerals")
    cfg, values = settings(name)
    done = read(folder / "complete.json")
    card = read(folder / "run.json")
    records = read(folder / "answers.json")
    with (folder / "outputs.jsonl").open() as file:
        texts = list(map(json.loads, file))
    ensure(
        cfg == card["config"] == done["config"]
        and done["predictions"] == digest(folder / "answers.json")
        and done["outputs"] == digest(folder / "outputs.jsonl"),
        "changed diagnostic",
    )
    score_generated(items(values), records, texts, cfg["budget"])
    verified = metrics(records)
    ensure(verified == done["result"], "changed metrics")
    proof = check_remote(card, verified)
    row = dict(
        name=name,
        url=card["url"],
        model=cfg["checkpoint"],
        receipt=digest(folder / "complete.json"),
        answers=done["predictions"],
        run=digest(folder / "run.json"),
        wandb=proof,
        summary=verified,
    )
    print(name, verified, flush=True)
    return row, flags(records)


def compare():
    study = read(ROOT / "audit" / "numbers-matched.json")
    records, results = zip(*(verify(k) for k in NAMES), strict=True)
    ensure(
        [v["weights"] for v in study["comparison"]] == [r["model"] for r in records[:2]],
        "matched training jobs",
    )
    effects = []
    for i, j in itertools.combinations(range(3), 2):
        values = paired(results[i], results[j])
        for metric, stats in values.items():
            effects.append(dict(reference=NAMES[i], candidate=NAMES[j], metric=metric, **stats))
        print(NAMES[j], "vs", NAMES[i], values, flush=True)
    write_json(
        DIRECTORY / "results.json",
        dict(records=records, effects=effects, source=digest(AUDIT), seed=SEED, reps=REPS),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=(*NAMES, "compare"))
    action = parser.parse_args().action
    compare() if action == "compare" else evaluate(action)
