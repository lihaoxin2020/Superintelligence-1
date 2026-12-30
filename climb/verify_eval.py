"""Re-score local predictions, check evaluation lineage, and verify aggregate W&B metrics."""

import argparse
import json
import math
from urllib.parse import urlsplit

import numpy as np

from climb import choices, math_eval
from climb.checkpoint import development_snapshot, run_dir
from climb.fetch import ROOT, SOURCES, digest, paths, raw_path
from climb.runtime import write_json
from climb.verify import ensure, read


def score_choices(items, records):
    ensure(len(items) == len(records) > 0, "missing examples")
    for i, (item, r) in enumerate(zip(items, records, strict=True)):
        ll = np.asarray(r["scores"])
        lengths = np.array([len(s) for s in item.endings])
        ensure(ll.shape == lengths.shape and min(lengths) and np.isfinite(ll).all(), "option scores")
        ensure(r["id"] == i and r["gold"] == item.label, "question order or label")
        for metric, key, scores in [("acc", "raw", ll), ("acc_norm", "norm", ll / lengths)]:
            winner = max(range(len(scores)), key=scores.__getitem__)
            ensure(r[key] == winner and r[metric] == int(winner == item.label), "choice mismatch")


def score_generated(items, records, outputs, budget):
    n = len(items)
    ensure(0 < n == len(records) == len(outputs), "wrong number of answers")
    texts = {r["id"]: r["completion"] for r in outputs}
    ensure(set(texts) == set(range(n)), "missing or repeated completion")
    for i, ((_, answer), r) in enumerate(zip(items, records, strict=True)):
        ensure(0 <= r["length"] <= budget, "invalid generated length")
        rescored = math_eval.answer_record(i, texts[i], answer, r["length"], budget)
        ensure(rescored == r, f"generated answer mismatch at {i}")
    correct = sum(r["correct"] for r in records)
    return dict(
        n=n,
        correct=correct,
        pass1=correct / n,
        invalid=sum(1 - x["valid"] for x in records),
        at_limit=sum(x["at_limit"] for x in records),
        think_and_boxed=sum(x["think_and_boxed"] for x in records),
        avg_length=sum(x["length"] for x in records) / n,
        truncated_prompts=0,
    )


def inspect_metrics(actual, expected, prefix=""):
    for key, value in expected.items():
        k = prefix + key
        ensure(
            k in actual and math.isclose(actual[k], value, rel_tol=1e-6, abs_tol=1e-10),
            f"mismatched evaluation metric {k}",
        )


def check_remote(run, metrics):
    import wandb

    parts = urlsplit(run["url"]).path.rstrip("/").split("/")
    ensure(parts[-2:] == ["runs", run["id"]], "invalid server reference")
    api = wandb.Api(timeout=45)
    online = api.run("/".join([*parts[-4:-2], run["id"]]))
    ensure(online.state == "finished", f"server state {online.state}")
    inspect_metrics(online.summary, metrics)
    return dict(id=run["id"], state=online.state, matched=len(metrics))


def check_summary(folder, cfg, metrics):
    if cfg["evaluator"] == choices.VERSION:
        tasks = choices.TEST if cfg["suite"] == "test" else choices.SCIENCE
        ensure(cfg["lm_tokenizer"] == SOURCES["released"]["rev"], "tokenizer")
        for key in tasks:
            split = choices.split_for(key, cfg["suite"])
            ensure(cfg["splits"][key] == split, "split")
            ensure(cfg["files"][key] == digest(choices.corpus_file(key, split)), "source digest")
            records = read(folder / (key + ".json"))
            score_choices(choices.read_items(key, split), records)
            inspect_metrics(metrics, choices.task_metrics(key, records))
        science = sum(metrics[t + "/" + k] for t, k in choices.HEADLINE.items()) / len(choices.HEADLINE)
        inspect_metrics(metrics, {"science/score": science})
    elif cfg["evaluator"] == math_eval.VERSION:
        ensure(cfg["tokenizer"] == SOURCES["released"]["rev"], "tokenizer")
        tasks = {"dev": ("gsm8k-dev",), "proxy": ("openmath-proxy",), "test": ("gsm8k", "math500")}[
            cfg["suite"]
        ]
        ensure(
            cfg["budget"] == 512 and cfg["temperature"] == 0 and cfg["effort"] == "medium",
            "decoding configuration",
        )
        if cfg["suite"] == "proxy":
            from climb.math_proxy import PROXY

            ensure(digest(PROXY) == cfg["proxy"], "changed proxy")
        else:
            ensure(digest(math_eval.gsm_path(cfg["suite"])) == cfg["gsm8k"], "changed GSM8K data")
        if "math500" in tasks:
            ensure(digest(paths("math500")[0]) == cfg["math500"], "changed MATH-500 data")
        for task in tasks:
            with (folder / (task + "-outputs.jsonl")).open() as f:
                outputs = [json.loads(line) for line in f]
            rows = read(folder / (task + ".json"))
            results = score_generated(math_eval.questions(task), rows, outputs, cfg["budget"])
            if task.startswith("gsm8k"):
                results.update(math_eval.by_calculations(rows, math_eval.gsm_rows(cfg["suite"])))
            inspect_metrics(metrics, results, task + "/")
    else:
        raise ValueError("unrecognized evaluator")
    return {task: metrics[task + "/n"] for task in tasks}


def audit(name, remote=False):
    folder = run_dir(name)
    complete = read(folder / "complete.json")
    run = read(folder / "run.json")
    cfg = run["config"]
    ensure(
        complete.keys() == set(cfg) | {"metrics"} and all(complete[k] == v for k, v in cfg.items()),
        "evaluation configuration changed",
    )
    source = cfg["model"]["source"]
    if "snapshot" in cfg:
        snapshot = development_snapshot(source, cfg["suite"])
        ensure(cfg["evaluator"] == choices.VERSION and snapshot == cfg["snapshot"], "snapshot source")
        ensure(cfg["model"]["step"] == snapshot["step"], "snapshot step mismatch")
        path = run_dir(source) / "latest.pt"
    elif source == SOURCES["released"]["repo"]:
        ensure(cfg["model"]["revision"] == SOURCES["released"]["rev"], "unexpected public weights")
        path = raw_path("released") / "model.safetensors"
    else:
        path = run_dir(source) / "latest.pt"
        ensure(
            read(path.parent / "complete.json")["checkpoint_sha256"] == cfg["model"]["sha256"],
            "source receipt",
        )
    ensure(digest(path) == cfg["model"]["sha256"], "different weights")
    metrics = complete["metrics"]
    merged = {}
    with (folder / "metrics.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            row.pop("utc")
            ensure(not (merged.keys() & row.keys()), "repeated metrics in journal")
            merged.update(row)
    ensure(merged == metrics, "local summary mismatch")
    counts = check_summary(folder, cfg, metrics)
    result = dict(
        name=name,
        model=source,
        sha256=cfg["model"]["sha256"],
        suite=cfg["suite"],
        evaluator=cfg["evaluator"],
        counts=counts,
        metrics=digest(folder / "metrics.jsonl"),
        predictions={t: digest(folder / (t + ".json")) for t in counts},
    )
    if remote:
        result["wandb"] = check_remote(run, metrics)
    out = ROOT / "audit" / "evaluations"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / (name + ("-online" if remote else "") + ".json"), result)
    print(name, counts, len(metrics), "online" if remote else "local", flush=True)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", nargs="+")
    ap.add_argument("--online", action="store_true")
    args = ap.parse_args()
    for name in args.name:
        audit(name, args.online)
