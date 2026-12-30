"""Separate literal support overlap from performance without the passage on SciQ validation."""

import argparse
from collections import Counter
import hashlib
import json
import re
import unicodedata

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from climb.checkpoint import load_model, run_dir
from climb.choices import VERSION, corpus_file, example, score
from climb.fetch import ROOT, digest, raw_path
from climb.paired import interval, paired_accuracy
from climb.runtime import Journal, revision, write_json
from climb.verify import ensure, read
from climb.verify_eval import check_remote, score_choices

SEED = 42178
MODES = ("original", "removed", "replaced")
SOURCE = "sciq"
SPLIT = "validation"


def normalized(s):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", s).casefold()))


def literal(support, options):
    passage = " " + normalized(support) + " "
    matches = []
    for j, text in enumerate(options):
        key = normalized(text)
        if key and " " + key + " " in passage:
            matches.append(j)
    return matches


def arrangement(rows):
    """Keep empty passages and permute nonempty ones, excluding even identical duplicates."""
    passages = [row["support"].strip() for row in rows]
    order = np.arange(len(rows))
    present = np.array([i for i, s in enumerate(passages) if s], dtype=np.int64)
    rng = np.random.default_rng(SEED)
    for _ in range(1000):
        order[present] = rng.permutation(present)
        if all(passages[i] != passages[order[i]] for i in present):
            return order.tolist()
    raise ValueError("could not form a permutation with different support passages")


def variants(rows):
    order = arrangement(rows)
    items = {mode: [] for mode in MODES}
    groups = []
    expected = []
    for i, row in enumerate(rows):
        original = example(SOURCE, row)
        items["original"].append(original)
        for mode, support in (("removed", ""), ("replaced", rows[order[i]]["support"])):
            items[mode].append(example(SOURCE, {**row, "support": support}))
        matches = literal(row["support"], original.endings)
        groups.append("none" if not matches else "one" if len(matches) == 1 else "several")
        chosen = matches or list(range(len(original.endings)))
        expected.append(int(original.label in chosen) / len(chosen))
    return items, dict(order=order, groups=groups, literal=expected)


def subset_scores(values, groups):
    values = np.array(values)
    ensure(len(values) == len(groups) and len(values) > 0, "invalid sample count")
    return {
        key: dict(n=int(idx.sum()), accuracy=float(values[idx].mean()))
        for key in ("all", "one", "none", "several")
        if (idx := np.array([key == "all" or key == label for label in groups])).any()
    }


def paired_gain(original, changed, orig_fit, changed_fit, draws=10000):
    """Difference in two supervised gains. Keep all four outcomes paired on each item."""
    vals = [np.asarray(x, dtype=int) for x in (original, changed, orig_fit, changed_fit)]
    ensure(len({v.shape for v in vals}) == 1 and all(np.isin(v, [0, 1]).all() for v in vals), "alignment")
    delta = (vals[2] - vals[0]) - (vals[3] - vals[1])
    p = np.bincount(delta + 2, minlength=5) / len(delta)
    weights = np.random.default_rng(SEED).multinomial(len(delta), p, size=draws)
    gap = weights @ np.arange(-2, 3) / len(delta)
    return dict(**interval(gap, delta.mean()), n=len(delta))


def summarize(records, grouping):
    stats = {}
    base = [r["acc"] for r in records["original"]]
    for mode, values in records.items():
        answers = [r["acc"] for r in values]
        for key, data in subset_scores(answers, grouping["groups"]).items():
            stats[f"{mode}/{key}"] = data["accuracy"]
        if mode != "original":
            changes, _ = paired_accuracy(base, answers, np.random.default_rng(SEED), 10000)
            for k in ("wins", "losses", "low", "high", "delta"):
                stats[f"{mode}/{k}"] = changes[k]
    return stats


def baseline(name, items, file_id):
    folder = run_dir(name + "-dev")
    cfg = read(folder / "complete.json")
    ensure(
        cfg["evaluator"] == VERSION and cfg["suite"] == "dev" and cfg["files"][SOURCE] == file_id,
        "expected matching validation scores",
    )
    original = read(folder / "sciq.json")
    score_choices(items["original"], original)
    ensure(np.mean([r["acc"] for r in original]) == cfg["metrics"]["sciq/acc"], "raw accuracy mismatch")
    return original, cfg


def inspect(name, items, group, file_id, action, online):
    original, base = baseline(name, items, file_id)
    records = dict(original=original)
    folder = run_dir(name + "-evidence")
    key = hashlib.sha256(json.dumps(group, sort_keys=True).encode()).hexdigest()
    info = dict(
        model=base["model"],
        data=file_id,
        choice_version=VERSION,
        assignment=key,
        batch=base["batch_size"],
        dtype=base["dtype"],
    )
    if action == "score":
        model, parent = load_model(name)
        model.bfloat16()
        ensure(
            info["model"] == parent and str(next(model.parameters()).dtype) == info["dtype"],
            "different model",
        )
        tok = Tokenizer.from_file(str(raw_path("released") / "tokenizer.json"))
        cfg = dict(info, commit=revision())
        log = Journal(folder, cfg, "diagnostic", group="sciq-evidence")
        try:
            for mode in MODES[1:]:
                records[mode] = score(model, tok, items[mode], info["batch"])
                write_json(folder / (mode + ".json"), records[mode])
            metrics = summarize(records, group)
            log.log(metrics)
            write_json(folder / "complete.json", dict(config=cfg, metrics=metrics))
            log.close()
        except BaseException:
            log.close(1)
            raise
    if action != "literal":
        run = read(folder / "run.json")
        complete = read(folder / "complete.json")
        cfg = run["config"]
        ensure(
            cfg == complete["config"] and all(cfg[k] == v for k, v in info.items()), "provenance mismatch"
        )
        for mode in MODES[1:]:
            records[mode] = read(folder / (mode + ".json"))
            score_choices(items[mode], records[mode])
        metrics = summarize(records, group)
        ensure(complete["metrics"] == metrics, "derived metrics mismatch")
        result = dict(
            name=name,
            url=run["url"],
            assignment=key,
            model=info["model"],
            metrics=metrics,
            matched=check_remote(run, metrics)["matched"] if online else None,
        )
        target = ROOT / "audit" / "evidence"
        target.mkdir(parents=True, exist_ok=True)
        suffix = "-online" if online else ""
        write_json(target / f"{name}{suffix}.json", result)
    print(name, summarize(records, group))
    return {mode: [r["acc"] for r in values] for mode, values in records.items()}


def compare(a, b):
    result = {}
    for mode in a:
        first, _ = paired_accuracy(a[mode], b[mode], np.random.default_rng(SEED), 10000)
        result[mode] = first
        if mode != "original":
            result[mode + "_difference_in_gains"] = paired_gain(
                a["original"], a[mode], b["original"], b[mode]
            )
    return result


def execute(args):
    path = corpus_file(SOURCE, SPLIT)
    rows = pq.read_table(path).to_pylist()
    file_id = digest(path)
    items, group = variants(rows)
    counts = Counter(group["groups"])
    print("empty support", sum(not r["support"].strip() for r in rows), dict(counts))
    print("literal rule", subset_scores(group["literal"], group["groups"]))
    ensure(args.action == "verify" or not args.online, "use --online only for verification")
    values = [inspect(key, items, group, file_id, args.action, args.online) for key in args.models]
    for model, scores in zip(args.models[1:], values[1:], strict=True):
        paired = compare(values[0], scores)
        print(model, "minus", args.models[0], paired)
        if args.online:
            out = ROOT / "audit" / "evidence"
            write_json(
                out / f"{model}-vs-{args.models[0]}-paired.json",
                dict(
                    reference=args.models[0],
                    candidate=model,
                    groups=dict(counts),
                    rule=subset_scores(group["literal"], group["groups"]),
                    results=paired,
                ),
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("literal", "score", "verify"))
    ap.add_argument("models", nargs="+")
    ap.add_argument("--online", action="store_true")
    execute(ap.parse_args())
