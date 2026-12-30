"""Audit the exact rows in an interleaved run and compare its optimization to G08."""

import argparse

import numpy as np

from climb.fetch import ROOT, digest
from climb.pretrain import step_batch
from climb.report import journal
from climb.row_order import independent_counts, plan, positions, shuffled_batch
from climb.runtime import EOS, write_json
from climb.spikes import AUDIT, FOCAL, RUNS, WIDTH, input_data
from climb.verify import ensure, read

BASE = RUNS[-2]
VARIANT = "i01-rows-73m-500m"
RECEIPT = AUDIT / "row-plan.json"


def verify_inputs():
    """Compare every input and target to an independent view of the audited stream."""
    tokens, meta = input_data()
    stats = read(AUDIT / "inputs.json")
    cfg = read(ROOT / "runs" / BASE / "training.json")["config"]
    order, record = plan(cfg)
    ensure(stats["sha256"] == meta["sha256"], "wrong content statistics")
    seq, batch = record["seq"], record["side"]
    ensure((len(order), seq, batch) == (3814, 2048, 64), "budget or shape")
    counts = independent_counts(tokens, cfg, record)
    content = stats["rows"]
    a = next((i for i in record["first_steps"] if i > 2600), None)
    ensure(
        record["first_steps"][0] == 101 and a == 2672 and len(record["first_steps"]) == 51,
        "block boundaries",
    )
    full = len(order) * WIDTH
    inputs = tokens[:full].reshape(-1, seq)
    targets = tokens[1 : full + 1].reshape(-1, seq)
    labels = changed = moved = 0
    document = {i: np.zeros(len(order), dtype=np.int64) for i in FOCAL}
    for pos, ids in enumerate(order):
        chosen = positions(order, pos)
        if chosen is None:
            x, y, n, valid = step_batch(tokens, pos * WIDTH, WIDTH, seq, 16, "cpu")
        else:
            changed += 1
            x, y, n, valid = shuffled_batch(tokens, chosen, seq, 16, "cpu")
        moved += int((ids != np.arange(pos * batch, (pos + 1) * batch)).sum())
        labels += valid
        expect = targets[ids].astype(np.int64)
        expect[inputs[ids] == EOS] = -100
        ensure(np.array_equal(x.numpy().reshape(batch, seq), inputs[ids]), "different input")
        ensure(np.array_equal(y.numpy().reshape(batch, seq), expect), "different target, lookahead or mask")
        ensure(n == WIDTH and counts[pos] == valid == int((expect != -100).sum()), "label counts")
        for i in FOCAL:
            row = content[i - 1]
            left, right = row["top_start"], row["top_end"]
            # The first token of the document is masked. EOS belongs to the document.
            # These are document bounds clipped to the original update so use input
            # positions and count the original row's unmasked predictions.
            src = (ids // batch) == i - 1
            for j in np.flatnonzero(src):
                first = int(ids[j]) * seq
                lo = max(0, left - first)
                hi = min(seq, right - first)
                if lo < hi:
                    document[i][pos] += np.count_nonzero(expect[j, lo:hi] != -100)
    x, y, n, valid = step_batch(tokens, full, WIDTH, seq, 16, "cpu")
    ensure(
        len(tokens) == 1 + full + n and positions(order, len(order)) is None and n < WIDTH, "unchanged tail"
    )
    ensure(np.array_equal(x.numpy().ravel()[:n], tokens[full:-1]), "final inputs")
    expect = tokens[full + 1 :].astype(np.int64)
    expect[tokens[full:-1] == EOS] = -100
    ensure(
        np.array_equal(y.numpy().ravel()[:n], expect) and (y.numpy().ravel()[n:] == -100).all(),
        "final targets",
    )
    labels += valid
    ensure(
        labels == sum(x["labels"] for x in content) and changed == 51 * 64 and moved == changed * 63,
        "row or label budget",
    )
    examples = []
    for i, series in document.items():
        first = next(v for v in record["first_steps"] if v <= i < v + batch)
        values = series[first - 1 : first - 1 + batch]
        row = content[i - 1]
        span = tokens[row["top_start"] : row["top_end"]]
        ensure(
            int(values.sum()) == int(series.sum()) == int((span != EOS).sum()),
            "missing document contributions",
        )
        examples.append(
            dict(
                step=i,
                first=first,
                last=first + batch - 1,
                fragment_labels=int(series.sum()),
                labels_by_step=values.tolist(),
                peak_labels=int(values.max()),
                updates=int((series > 0).sum()),
                before_fraction=int(values.sum()) / row["labels"],
                peak_fraction=float(np.max(values / counts[first - 1 : first - 1 + batch])),
            )
        )
    receipt = dict(
        order=record,
        sha256=meta["sha256"],
        labels=labels,
        moved=moved,
        changed=changed,
        full_rows=int(order.size),
        examples=examples,
    )
    write_json(RECEIPT, receipt)
    print(receipt)


def gradient_summary(values):
    v = np.asarray(values)
    ensure(v.ndim == 1 and len(v) > 0 and (v > 0).all() and np.isfinite(v).all(), "bad gradient values")
    return dict(
        updates=len(v),
        above_clip=int((v > 1).sum()),
        median=float(np.median(v)),
        p99=float(np.quantile(v, 0.99)),
        peak=float(v.max()),
    )


def trace(rows, example, interleaved):
    """Positions of the *original fragment*, including valid lookahead predictions."""
    first, last, step = (example[k] for k in ("first", "last", "step"))
    ensure(1 <= first <= step <= last <= len(rows), "missing steps")
    labels = list(example["labels_by_step"])
    total = example["fragment_labels"]
    ensure(
        len(labels) == last - first + 1
        and sum(labels) == total
        and min(labels) >= 0
        and max(labels) == example["peak_labels"]
        and sum(v > 0 for v in labels) == example["updates"],
        "wrong document fragment",
    )
    out = []
    for offset, size in enumerate(labels):
        current = first + offset
        r = rows[current - 1]
        seen = size if interleaved else total * (current == step)
        valid = r["train/labels"]
        ensure(current == r["progress/step"] and seen <= valid, "trace alignment")
        out.append(
            dict(
                original_step=step,
                step=current,
                document_labels=seen,
                labels=valid,
                fraction=seen / valid,
                norm=r["optim/grad_norm"],
                loss=r["train/loss"],
            )
        )
    target = example["peak_fraction" if interleaved else "before_fraction"]
    ensure(abs(max(x["fraction"] for x in out) - target) < 1e-12, "wrong document fraction")
    return out


def compare():
    source = read(RECEIPT)
    starts = source["order"]["first_steps"]
    changed = np.concatenate([np.arange(k - 1, k + 63) for k in starts])
    series = {"all_changed": changed}
    for example in source["examples"]:
        series[str(example["step"])] = np.arange(example["first"] - 1, example["last"])
    fixed = first = None
    runs = []
    for i, name in enumerate((BASE, VARIANT)):
        p = ROOT / "runs" / name
        record = read(p / "run.json")
        proof = read(ROOT / "audit" / "runs" / f"{name}-online.json")
        ensure(
            proof["metadata"] == digest(p / "run.json") and proof["metrics"] == digest(p / "metrics.jsonl"),
            "verification mismatch",
        )
        settings = dict(record["config"])
        order = settings.pop("row_order", None)
        ensure(order == (source["order"] if i else None), "wrong order")
        training = read(p / "training.json")
        if i == 0:
            fixed = (settings, training["config"])
        ensure(
            fixed == (settings, training["config"]) and settings["data_hash"] == source["sha256"],
            "changed settings",
        )
        rows = journal(p)
        ensure(
            len(rows) == proof["wandb"]["matched"] == 3815 and source["labels"] == proof["labels"],
            "incomplete audit",
        )
        prefix = np.array([[r["train/loss"], r["optim/grad_norm"]] for r in rows[:100]])
        if i == 0:
            first = prefix
        warmup = np.max(np.abs(first - prefix), axis=0)
        norms = np.asarray([r["optim/grad_norm"] for r in rows])
        scores = read(ROOT / "audit" / "evaluations" / f"{name}-dev-online.json")
        ensure(scores["sha256"] == proof["sha256"], "changed model")
        science = read(p.parent / (name + "-dev") / "complete.json")["metrics"]["science/score"]
        runs.append(
            dict(
                name=name,
                url=record["url"],
                checkpoint=proof["sha256"],
                loss=proof["mean_loss"],
                science=science,
                loop_s=proof["wall_to_last_log_seconds"],
                max_prefix_loss_delta=float(warmup[0]),
                max_prefix_norm_delta=float(warmup[1]),
                groups={k: gradient_summary(norms[s]) for k, s in series.items()},
                history=proof["metrics"],
                interleaved=bool(i),
                traces=[r for example in source["examples"] for r in trace(rows, example, bool(i))],
            )
        )
        print({k: v for k, v in runs[-1].items() if k != "traces"})
    write_json(AUDIT / "row-effect.json", dict(inputs=digest(RECEIPT), runs=runs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("inputs", "compare"))
    (verify_inputs if parser.parse_args().mode == "inputs" else compare)()
