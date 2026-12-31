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


def check_pair(a, b, left, right):
    ensure(a["lr"] == 0.0002 and a["initial"] == b["initial"], "different starting model or rate")
    ensure(b["retain_kl"] == 0.5 and b["reference"] == a["initial"]["sha256"], "retention settings")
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


def contrast(size):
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
    for r, rows, weight in ((a, left, 0.0), (b, right, 0.5)):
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
    return [a, b]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("size", choices=["initial", "expanded"])
    size = ap.parse_args().size
    rows = contrast(size)
    out = ROOT / "audit" / "arithmetic_retention"
    out.mkdir(exist_ok=True, parents=True)
    write_json(out / (size + ".json"), rows)
    for row in rows:
        print(row)
