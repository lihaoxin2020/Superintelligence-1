"""Describe the batches behind two gradient spikes without publishing the text."""

import argparse
import re
from collections import Counter

import numpy as np

from climb.fetch import ROOT, digest
from climb.prepare import tokenizer
from climb.repetition import boundaries, recover
from climb.report import journal
from climb.runtime import EOS, write_json
from climb.verify import ensure, read

STREAM = "quota-500000000-1337"
WIDTH = 131_072
FOCAL = (821, 1206)
CONTROL = (726, 995, 1542)
AUDIT = ROOT / "audit" / "spike-probe"
RUNS = (
    "b01-token-73m-500m",
    "b02-token-73m-500m",
    "d01-attnres-73m-500m",
    "e01-bigram-73m-500m",
    "g08-rates-73m-500m",
    "g09-routed-73m-500m",
)


def input_data():
    base = ROOT / "corpus" / STREAM
    path = base / "train.u16"
    meta = read(base / "manifest.json")
    ensure(
        digest(path) == meta["sha256"] == read(ROOT / "audit" / STREAM / "summary.json")["sha256"],
        "input changed",
    )
    tokens = np.memmap(path, mode="r", dtype="<u2")
    ensure(len(tokens) == 500_000_001, "budget")
    return tokens, meta


def largest(edges, left, right):
    """Identify the largest document fragment in this half-open interval. First wins ties."""
    ensure(0 <= left < right <= edges[-1], "extent")
    first = int(np.searchsorted(edges, left, side="right")) - 1
    after = int(np.searchsorted(edges, right, side="left"))
    widths = np.diff(np.clip(edges[first : after + 1], left, right))
    ensure(int(widths.sum()) == right - left and (widths > 0).all(), "batch coverage")
    return first, widths, int(first + np.argmax(widths))


def fourgram_repeat(x):
    """Count excess copies within the input batch. Exclude all windows touching an EOS."""
    ensure(
        x.dtype == np.dtype("<u2") and x.ndim == 1 and x.flags.c_contiguous, "expected contiguous uint16"
    )
    if x.size < 4:
        return 0, 0
    # This key contains all four 16-bit IDs, with no possible hash collision.
    w = np.lib.stride_tricks.sliding_window_view(x, 4)
    valid = (w[:, 0] != EOS) & (w[:, 1] != EOS) & (w[:, 2] != EOS) & (w[:, 3] != EOS)
    keys = w.view("<u8")[:, 0][valid]
    # There is one unique copy for each distinct key, including overlapping copies.
    keys.sort()
    return int(np.count_nonzero(keys[1:] == keys[:-1])), int(len(keys))


def describe(tokens, edges, names, fallback, left, right):
    first, widths, top = largest(edges, left, right)
    counts = Counter()
    for i, amount in enumerate(widths, first):
        counts[str(names[i])] += int(amount)
    x = tokens[left:right]
    c = np.bincount(x, minlength=EOS + 1)
    c[EOS] = 0
    j = int(c.argmax())
    n = int(c.sum())
    repeated, possible = fourgram_repeat(x)
    start, end = int(max(edges[top], left)), int(min(edges[top + 1], right))
    return dict(
        tokens=int(x.size),
        labels=n,
        documents=len(widths),
        sources=dict(counts),
        top=top,
        source=str(names[top]),
        top_start=start,
        top_end=end,
        top_share=(end - start) / x.size,
        max_id=j,
        max_id_count=int(c[j]),
        max_id_share=int(c[j]) / n,
        byte_share=int(c[fallback].sum()) / n,
        repeated_4grams=repeated,
        valid_4grams=possible,
        repeat_share=repeated / max(1, possible),
    )


def rank(values, value):
    """Descending competition rank. Ties share the best rank."""
    return int(np.count_nonzero(np.asarray(values) > value)) + 1


def scan():
    tokens, meta = input_data()
    edges = boundaries(tokens)
    sources = recover(meta, edges)
    tok = tokenizer()
    byte = np.asarray(
        [bool(re.fullmatch(r"<0x[0-9a-fA-F]{2}>", tok.id_to_token(i) or "")) for i in range(EOS + 1)]
    )
    ensure(byte.sum() == 256, "unexpected byte vocabulary")
    rows = []
    for i, offset in enumerate(range(0, len(tokens) - 1, WIDTH), 1):
        row = describe(tokens, edges, sources, byte, offset, min(offset + WIDTH, len(tokens) - 1))
        if i in (*CONTROL, *FOCAL):
            fragment = tokens[row["top_start"] : row["top_end"]]
            raw = tok.decode(fragment[fragment != EOS].tolist(), skip_special_tokens=False)
            row.update(
                top_chars=len(raw),
                top_tibetan_block_chars=sum("\u0F00" <= c <= "\u0FFF" for c in raw),
                top_parentheses=raw.count("("),
                top_tabs=raw.count("\t"),
                top_bytes=int(byte[fragment].sum()),
            )
        rows.append(dict(step=i, **row))
    fields = ["documents", "top_share", "max_id_share", "byte_share", "repeat_share"]
    comparison = {}
    # Describe all 3,815 batches and use the other full batches as a reference for content.
    rest = [r for r in rows if r["step"] not in FOCAL and r["tokens"] == WIDTH]
    for key in fields:
        v = np.asarray([r[key] for r in rest])
        values = np.asarray([r[key] for r in rows if r["tokens"] == WIDTH])
        comparison[key] = dict(
            other_n=len(rest),
            median=float(np.median(v)),
            p99=float(np.quantile(v, 0.99)),
            highest_full_step=int(values.argmax()) + 1,
            highest_full_value=float(values.max()),
            ranks={str(i): rank(values, rows[i - 1][key]) for i in FOCAL},
        )
    ensure(
        len(rows) == 3815 and sum(r["labels"] for r in rows) == len(tokens) - len(edges),
        "unexpected coverage",
    )
    AUDIT.mkdir(exist_ok=True, parents=True)
    write_json(AUDIT / "inputs.json", dict(sha256=meta["sha256"], rows=rows, comparison=comparison))
    for i in sorted((*CONTROL, *FOCAL)):
        print(rows[i - 1])
    for k, v in comparison.items():
        print(k, v)


def compare():
    batches = read(AUDIT / "inputs.json")
    ensure(batches["sha256"] == read(ROOT / "audit" / STREAM / "summary.json")["sha256"], "input")
    result = []
    for name in RUNS:
        base = ROOT / "runs" / name
        online = read(ROOT / "audit" / "runs" / f"{name}-online.json")
        card = read(base / "run.json")
        ensure(
            digest(base / "metrics.jsonl") == online["metrics"]
            and digest(base / "run.json") == online["metadata"],
            "changed history",
        )
        ensure(
            card["config"]["data_hash"] == batches["sha256"] and card["id"] == online["wandb"]["id"],
            "mismatched stream or run",
        )
        rows = journal(base)
        ensure(len(rows) == len(batches["rows"]) == online["wandb"]["matched"] == 3815, "incomplete run")
        ensure(
            all(
                r["train/labels"] == b["labels"] and r["progress/step"] == b["step"]
                for r, b in zip(rows, batches["rows"])
            ),
            "unaligned batches",
        )
        norms = np.asarray([r["optim/grad_norm"] for r in rows])[500:]
        ensure(np.isfinite(norms).all() and (norms > 0).all(), "gradient norms")
        series = []
        for i in sorted((*CONTROL, *FOCAL)):
            g = rows[i - 1]["optim/grad_norm"]
            series.append(
                dict(
                    step=i,
                    norm=g,
                    rank=rank(norms, g),
                    multiple=g / float(np.median(norms)),
                    loss=rows[i - 1]["train/loss"],
                )
            )
        result.append(
            dict(
                name=name,
                url=card["url"],
                n=len(norms),
                median=float(np.median(norms)),
                peak=501 + int(norms.argmax()),
                observations=series,
            )
        )
        print(name, result[-1]["peak"], [(r["step"], round(r["norm"], 3), r["rank"]) for r in series])
    write_json(
        AUDIT / "results.json",
        dict(sha256=batches["sha256"], inputs=digest(AUDIT / "inputs.json"), runs=result),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["scan", "compare"])
    (scan if parser.parse_args().action == "scan" else compare)()
