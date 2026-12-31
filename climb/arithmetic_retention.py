"""Check the effects of preserving the parent's text predictions while practicing arithmetic."""

import argparse
import statistics

from climb.arithmetic_ladder import STYLES, choose_style, history, parent_info
from climb.fetch import ROOT
from climb.joint import development
from climb.lessons import H, PRACTICE, lesson, match
from climb.runtime import write_json
from climb.shortlist import text_loss
from climb.verify import ensure


WEAKER = {0.05: "h-retain-050", 0.005: "h-retain-005"}


def check_pair(a, b, left, right, *, coefficient=0.5):
    ensure(a["lr"] == 0.0002 and a["initial"] == b["initial"], "different starting model or rate")
    ensure(
        coefficient in (0.5, *WEAKER)
        and b["retain_kl"] == coefficient
        and b["reference"] == a["initial"]["sha256"],
        "retention settings",
    )
    keep = {k: v for k, v in b.items() if k not in ("reference", "retain_kl", "replay", "replay_graph")}
    match(a, keep, left, right)
    for i, (x, y) in enumerate(zip(left, right, strict=True), 1):
        ensure(
            x.get("progress/replay_positions", 0) == 0 and x.get("progress/replay_targets", 0) == 0,
            "control used extra text",
        )
        ensure(
            y["progress/replay_positions"] == i * 2048 and y["progress/replay_targets"] == i * 256,
            "wrong replay budget",
        )


def check_replay(first, weaker, weight):
    ensure(weight in WEAKER and first["retain_kl"] == 0.5, "unknown comparison")
    ensure(dict(first, retain_kl=weight) == weaker, "expected coefficient to be the only difference")


def contrast(size, *, weaker=False):
    ensure(not weaker or size == "expanded", "weaker penalties apply only to the expanded lesson")
    ensure(size in ("initial", "expanded"), "unknown arithmetic budget")
    stats = {n: lesson(n) for n in (STYLES if size == "initial" else PRACTICE)}
    options = {n: r for n, (r, _) in stats.items()}
    if size == "initial":
        n = choose_style(options)
    else:
        n = min(options, key=lambda k: (-options[k]["proxy"], -options[k]["gsm"], options[k]["text"], k))
    comparison = n + "-retain"
    a, conf = stats[n]
    b, other = lesson(comparison, retention=0.5)
    left, right = history(n), history(comparison)
    check_pair(conf, other, left, right)
    parent, checksum, _ = parent_info(H)
    before = text_loss(parent, checksum)
    base_science = development(H, checksum, "-dev", "science/score")
    conditions = [(a, left, 0.0), (b, right, 0.5)]
    if weaker:
        ensure(a["text"] - before >= 0.1, "unpenalized text drift below decision threshold")
        for value, trial in WEAKER.items():
            arm, settings = lesson(trial, retention=value)
            observed = history(trial)
            check_pair(conf, settings, left, observed, coefficient=value)
            check_replay(other, settings, value)
            conditions.append((arm, observed, value))
    for r, rows, weight in conditions:
        ensure(r["parent"] == H and r["source_sha256"] == checksum, "wrong parent")
        score = development(r["name"], r["sha256"], "-dev", "science/score")
        r.update(
            size=size,
            kl=weight,
            science=score,
            science_change=score - base_science,
            text_change=r["text"] - before,
            replay_positions=rows[-1].get("progress/replay_positions", 0),
            replay_targets=rows[-1].get("progress/replay_targets", 0),
            examples=sum(x["train/batch_examples"] for x in rows),
            graph_steps=sum(x.get("runtime/kl_graph", 0) for x in rows),
            median_step_s=statistics.median(x["speed/step_s"] for x in rows[1:]),
        )
        ensure(r["examples"] == (307389 if size == "initial" else 1229556), "wrong budget")
    return [r for r, _, _ in conditions]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("size", choices=["initial", "expanded"])
    ap.add_argument("--weaker", action="store_true")
    args = ap.parse_args()
    size = args.size
    rows = contrast(size, weaker=args.weaker)
    out = ROOT / "audit" / "arithmetic_retention"
    out.mkdir(exist_ok=True, parents=True)
    write_json(out / (size + ("-weaker.json" if args.weaker else ".json")), rows)
    for row in rows:
        print(row)
