"""Can a math model supply a result if we give it the last operation? Development only."""

import argparse
from collections import Counter
from decimal import Decimal
import re

import numpy as np
import torch
from tokenizers import Tokenizer

from climb.checkpoint import load_model, run_dir
from climb.decode import Decoder
from climb.equations import equations
from climb.fetch import ROOT, digest, raw_path
from climb.math_eval import STOPS, VERSION, chat_prompt, gsm_path, gsm_rows
from climb.paired import paired_accuracy
from climb.runtime import Journal, revision, write_json
from climb.verify import ensure, read
from climb.verify_eval import check_remote

MODES = ("equation", "trace")
OPERATIONS = {"+": "plus", "-": "minus", "*": "times", "/": "divide"}
BUDGET = 24
BATCH = 128


def examples(rows):
    result = []
    for i, row in enumerate(rows):
        trace = equations(row["answer"])
        if not trace:
            continue
        match = re.fullmatch(r"([0-9]+)([+*/-])([0-9]+) = ([0-9]+)", trace.splitlines()[-1])
        if not match:
            continue
        x, op, y, target = match.groups()
        prefix = chat_prompt(row["question"]) + "<think>\n"
        full = trace.rsplit(" = ", 1)[0] + " ="
        question = re.sub(r"(?<=\d),(?=\d{3}\b)", "", row["question"])
        digits = re.findall(r"\d+", question + "\n" + full)
        result.append(
            dict(
                id=i,
                operation=OPERATIONS[op],
                target=int(target),
                equation=prefix + f"{x}{op}{y} =",
                trace=prefix + full,
                seen=int(target in digits),
            )
        )
    return result


def parse(text, reached_limit):
    """Read one leading number. Never search for an answer later in the continuation."""
    match = re.match(r"\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)", text)
    if not match:
        return None
    tail = text[match.end() :]
    if not tail and reached_limit:
        return None
    if re.match(r"(?:[.,]\d|[\w%]|[ \t]*[-+*/×÷^])", tail):
        return None
    return Decimal(match[1].replace(",", ""))


@torch.inference_mode()
def generate(model, tok, items):
    batch = [
        (x["id"], mode, tok.encode(x[mode], add_special_tokens=False).ids) for x in items for mode in MODES
    ]
    batch.sort(key=lambda x: len(x[2]))
    capacity = len(batch[-1][-1]) + BUDGET
    decoder = Decoder(model, BATCH, capacity, graph=True, temperature=0, stops=STOPS)
    output = []
    for i in range(0, len(batch), BATCH):
        part = batch[i : i + BATCH]
        outputs = decoder.generate([x[2] for x in part], BUDGET)
        for (item, mode, _), ids in zip(part, outputs, strict=True):
            output.append(dict(id=item, mode=mode, tokens=ids))
    return output


def summarize(items, natural, outputs, tok):
    indexed = {(x["id"], x["mode"]): x["tokens"] for x in outputs}
    required = {(x["id"], mode) for x in items for mode in MODES}
    ensure(indexed.keys() == required and len(indexed) == len(outputs), "wrong question IDs")
    by_group = {}
    scores = {k: [] for k in ("original", *MODES)}
    for item in items:
        i = item["id"]
        row = natural[i]
        ensure(row["id"] == i and row["correct"] in (0, 1), "original item")
        cnt = Counter(n=1, original=row["correct"], original_invalid=int(not row["valid"]))
        for mode in MODES:
            ids = indexed[i, mode]
            ensure(len(ids) <= BUDGET and all(0 <= v < 32064 and v not in STOPS for v in ids), "bad tokens")
            text = tok.decode(ids, skip_special_tokens=False)
            value = parse(text, len(ids) == BUDGET)
            cnt[mode] = int(value == item["target"])
            cnt[mode + "_invalid"] = int(value is None)
        for key in scores:
            scores[key].append(cnt[key])
        for group in ("all", item["operation"], "visible" if item["seen"] else "unseen"):
            by_group.setdefault(group, Counter()).update(cnt)
    rng = np.random.default_rng(82931)
    comparisons = {}
    for left, right in (("original", "equation"), ("original", "trace"), ("equation", "trace")):
        data, _ = paired_accuracy(scores[left], scores[right], rng, 10000)
        comparisons[f"{right}_vs_{left}"] = data
    return dict(groups={k: dict(v) for k, v in by_group.items()}, comparisons=comparisons)


def run(name, verify=False, online=True):
    base = run_dir(name + "-math-dev")
    card = read(base / "complete.json")
    check = read(ROOT / "audit" / "evaluations" / (base.name + ("-online" if online else "") + ".json"))
    file = base / "gsm8k-dev.json"
    ensure(digest(file) == check["predictions"]["gsm8k-dev"], "base predictions changed")
    ensure(
        check["sha256"] == card["model"]["sha256"]
        and card["suite"] == "dev"
        and card["evaluator"] == VERSION
        and card["temperature"] == 0
        and card["budget"] == 512
        and card["gsm8k"] == digest(gsm_path("dev")),
        "base configuration",
    )
    items = examples(gsm_rows("dev"))
    ensure(len(items) == 380, "changed development subset")
    tok = Tokenizer.from_file(str(raw_path("released") / "tokenizer.json"))
    folder = run_dir(name + "-last-equation")
    settings = dict(
        model=card["model"],
        suite="dev",
        task="last-equation-1",
        original=digest(file),
        source=card["gsm8k"],
        batch=BATCH,
        budget=BUDGET,
        temperature=0,
        tokenizer=card["tokenizer"],
    )
    if verify:
        outputs = read(folder / "outputs.json")
        result = summarize(items, read(file), outputs, tok)
        done = read(folder / "complete.json")
        run = read(folder / "run.json")
        ensure(
            result == done["result"]
            and run["config"] == done["settings"]
            and all(run["config"][k] == v for k, v in settings.items()),
            "diagnostic changed",
        )
        ensure(digest(folder / "outputs.json") == done["outputs"], "generation changed")
        audit = dict(sha256=check["sha256"], outputs=done["outputs"], original=digest(file))
        if online:
            audit.update(wandb=check_remote(run, metrics(result)))
        dest = ROOT / "audit" / "arithmetic"
        dest.mkdir(parents=True, exist_ok=True)
        write_json(dest / (folder.name + ("-online" if online else "") + ".json"), audit)
    else:
        model, info = load_model(name)
        ensure(info == card["model"], "different model from benchmark")
        settings.update(commit=revision())
        journal = Journal(
            folder, settings, "diagnostic", "online" if online else "offline", group="arithmetic"
        )
        try:
            outputs = generate(model.bfloat16(), tok, items)
            result = summarize(items, read(file), outputs, tok)
            write_json(folder / "outputs.json", outputs)
            write_json(
                folder / "complete.json",
                dict(settings=settings, result=result, outputs=digest(folder / "outputs.json")),
            )
            journal.log(metrics(result))
        except BaseException:
            journal.close(1)
            raise
        journal.close()
    print(name, result["groups"]["all"], result["comparisons"]["trace_vs_original"])


def metrics(result):
    return {
        f"{key}/{metric}": value
        for key, counts in result["groups"].items()
        for metric, value in counts.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    for name in args.models:
        run(name, verify=args.verify, online=not args.offline)
