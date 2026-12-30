"""Resample matched text blocks or examples, keeping the scoring rule fixed."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from climb.checkpoint import load_model, run_dir
from climb.choices import HEADLINE, SCIENCE, TEST
from climb.fetch import ROOT
from climb.runtime import DEV, EOS, dev_data, dev_ids, write_json


def read(path):
    return json.loads(path.read_text())


def interval(samples, estimate):
    low, high = np.quantile(samples, [0.025, 0.975])
    return dict(delta=float(estimate), low=float(low), high=float(high))


def paired_accuracy(reference, candidate, rng, reps):
    """Empirical paired bootstrap. A possible draw is a win, a loss or a tie."""
    diff = np.array(candidate, dtype=np.int32) - np.array(reference, dtype=np.int32)
    n = len(diff)
    if n == 0 or len(reference) != len(candidate) or not np.isin(diff, [-1, 0, 1]).all():
        raise ValueError("expected matching binary items")
    p = np.bincount(diff + 1, minlength=3) / n
    loss, tie, win = rng.multinomial(n, p, size=reps).T
    sample = (win - loss) / n
    return dict(
        **interval(sample, diff.mean()),
        n=n,
        reference=float(np.mean(reference)),
        candidate=float(np.mean(candidate)),
        wins=int((diff == 1).sum()),
        losses=int((diff == -1).sum()),
    ), sample


def paired_nll(reference, candidate, rng, reps):
    """The columns are summed token loss and number of valid labels."""
    a, b = np.array(reference), np.array(candidate)
    if a.shape != b.shape or not np.array_equal(a[:, 1], b[:, 1]) or (a[:, 1] <= 0).any():
        raise ValueError("incompatible text blocks")
    weights = rng.multinomial(len(a), [1 / len(a)] * len(a), size=reps)
    sample = (weights @ (b[:, 0] - a[:, 0])) / (weights @ a[:, 1])
    ref = a[:, 0].sum() / a[:, 1].sum()
    new = b[:, 0].sum() / b[:, 1].sum()
    return dict(
        **interval(sample, new - ref),
        reference=float(ref),
        candidate=float(new),
        blocks=len(a),
        labels=int(a[:, 1].sum()),
    ), sample


@torch.inference_mode()
def windows(name):
    path = ROOT / "audit" / f"windows-{name}.json"
    if path.exists():
        obj = read(path)
        if obj["holdouts"] != dev_ids():
            raise ValueError("different validation data from cached scores")
        if (
            name != "released"
            and read(run_dir(name) / "complete.json")["checkpoint_sha256"] != obj["model"]["sha256"]
        ):
            raise ValueError("changed model, cannot reuse scores")
        return obj["losses"]
    m, info = load_model(name)
    targets = read(run_dir(name) / "complete.json") if name != "released" else None
    losses = text_blocks(m, dev_data(), targets)
    path.parent.mkdir(exist_ok=True, parents=True)
    write_json(path, dict(model=info, holdouts=dev_ids(), losses=losses))
    return losses


@torch.inference_mode()
def text_blocks(m, data, targets=None):
    """Per-window losses, also usable on disposable in-memory models."""
    losses = {}
    seq = m.cfg.max_seq_len
    for k, x in data.items():
        ids = torch.as_tensor(x.astype(np.int64), device="cuda")
        stats = []
        for t in range(0, len(x) - 1, 4 * seq):
            buf = ids[t : t + 4 * seq + 1]
            inputs = buf[:-1].view(-1, seq)
            labels = buf[1:].view(-1, seq).masked_fill(inputs == EOS, -100)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = m(inputs, eos_token_id=EOS)
                nll = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="sum")
            stats.append([nll.item(), int(labels.ne(-100).sum())])
            del logits
        average = sum(v[0] for v in stats) / sum(v[1] for v in stats)
        if (
            targets is not None
            and f"val/{k}_loss" in targets
            and abs(average - targets[f"val/{k}_loss"]) > 1e-4
        ):
            raise ValueError(f"checkpoint replay mismatch for {k}")
        losses[k] = stats
    return losses


def average(results, draws, keys):
    a, b = (np.mean([results[k][m] for k in keys]) for m in ("reference", "candidate"))
    boot = np.stack([draws[k] for k in keys]).mean(axis=0)
    return dict(**interval(boot, b - a), reference=float(a), candidate=float(b))


def compare_text(ref, model, seed, reps):
    return compare_blocks(windows(ref), windows(model), seed, reps)


def compare_blocks(a, b, seed, reps):
    results, draws = {}, {}
    rng = np.random.default_rng(seed)
    for k in DEV:
        results[k], draws[k] = paired_nll(a[k], b[k], rng, reps)
    results["mean"] = average(results, draws, DEV)
    return results


def exclusions(suite, extras=()):
    hits = {}
    if "gsm8k-dev" in suite or "openmath-proxy" in suite:
        receipt = read(ROOT / "audit" / "proxy-overlap.json")
        for source in receipt["receipts"].values():
            for key, i in source["hits"]:
                task = "openmath-proxy" if key == "proxy" else key
                hits.setdefault((task, "dev"), set()).add(i)
        for folder in extras:
            path = audit_folder(folder) / "math-overlap.json"
            for task, i in read(path)["hits"]:
                hits.setdefault((task, "dev"), set()).add(i)
        return hits
    pilot = [f"{recipe}-500000000-1337" for recipe in ("baseline", "quota", "curated-clean")]
    for folder in [*pilot, *extras]:
        path = audit_folder(folder) / "matches.json"
        for task, split, i, n in read(path):
            hits.setdefault((task, split), set()).add(i)
    return hits


def audit_folder(folder):
    if Path(folder).name != folder or folder in (".", "..", ""):
        raise ValueError("invalid corpus name")
    path = ROOT / "audit" / folder
    if read(path / "summary.json")["sha256"] != read(ROOT / "corpus" / folder / "manifest.json")["sha256"]:
        raise ValueError("mismatched audit digest")
    return path


def compare_items(left, right, suite, seed, reps, clean=False, extras=(), *, omit=None):
    a, b = run_dir(left), run_dir(right)
    left_info, right_info = [read(path / "complete.json") for path in (a, b)]
    for key in (
        "suite",
        "evaluator",
        "files",
        "splits",
        "temperature",
        "budget",
        "effort",
        "dtype",
        "gsm8k",
        "math500",
        "tokenizer",
        "lm_tokenizer",
        "proxy",
    ):
        if left_info.get(key) != right_info.get(key):
            raise ValueError(f"different comparison configuration for {key}")
    rng = np.random.default_rng(seed)
    blocked = exclusions(suite, extras) if clean else {}
    results, draws = {}, {}
    for task in suite:
        default_split = "dev" if task in ("gsm8k-dev", "openmath-proxy") else "test"
        split = left_info.get("splits", {}).get(task, default_split)
        ignored = blocked.get((task, split), set()) | set((omit or {}).get((task, split), ()))
        records = [read(path / f"{task}.json") for path in (a, b)]
        if len(records[0]) != len(records[1]):
            raise ValueError("unequal sample counts")
        n = len(records[0])
        if len(ignored) >= n or any(not 0 <= i < n for i in ignored):
            raise ValueError("invalid excluded rows")
        for idx, (x, y) in enumerate(zip(*records)):
            if (x["id"], y["id"]) != (idx, idx) or x.get("gold") != y.get("gold"):
                raise ValueError("item order or target mismatch")
        metrics = (
            ("correct",)
            if "correct" in records[0][0]
            else (("acc",) if task == "winogrande" else ("acc", "acc_norm"))
        )
        for metric in metrics:
            k = task + "/" + metric
            x, y = (
                [record[metric] for i, record in enumerate(rows) if i not in ignored] for rows in records
            )
            results[k], draws[k] = paired_accuracy(x, y, rng, reps)
    if all(k in suite for k in SCIENCE):
        keys = [k + "/" + HEADLINE[k] for k in SCIENCE]
        results["science"] = average(results, draws, keys)
    return results


def report(a):
    run_dir(a.reference)
    run_dir(a.candidate)
    args = (a.seed, a.reps)
    if a.extra_stream and not a.clean:
        raise ValueError("--extra-stream requires --clean")
    if a.measure == "text":
        if a.clean:
            raise ValueError("use climb.sensitivity for text span exclusions")
        results = compare_text(a.reference, a.candidate, *args)
    else:
        names = dict(
            dev=SCIENCE,
            test=TEST,
            math=("gsm8k", "math500"),
            mathdev=("gsm8k-dev",),
            mathproxy=("openmath-proxy",),
        )[a.measure]
        results = compare_items(
            a.reference, a.candidate, names, *args, clean=a.clean, extras=a.extra_stream
        )
    out = ROOT / "audit" / "pairs"
    out.mkdir(parents=True, exist_ok=True)
    suffix = "-clean" if a.clean else ""
    if a.extra_stream:
        suffix += "-" + "-".join(a.extra_stream)
    file = out / f"{a.candidate}-vs-{a.reference}-{a.measure}{suffix}.json"
    write_json(file, dict(**vars(a), results=results))
    for k, v in results.items():
        print(k, " ".join(f"{v[p]:.5f}" for p in ("reference", "candidate", "delta", "low", "high")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("measure", choices=("text", "dev", "test", "math", "mathdev", "mathproxy"))
    ap.add_argument("reference")
    ap.add_argument("candidate")
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--extra-stream", action="append", default=[])
    ap.add_argument("--seed", type=int, default=417)
    ap.add_argument("--reps", type=int, default=10000)
    report(ap.parse_args())
