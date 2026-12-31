"""Apply the separate H01 reading check to development scores after the main choices are frozen."""

import argparse
import math

from climb import finalists, joint, selection
from climb.arithmetic_retention import contrast
from climb.fetch import ROOT, digest
from climb.lessons import H
from climb.runtime import write_json
from climb.verify import ensure, read

LIMIT = math.log1p(0.05)
AUDIT = ROOT / "audit"
PENALTIES = AUDIT / "arithmetic_retention" / "expanded-weaker.json"
DEST = AUDIT / "reading-comparison.json"


def allowed(increase):
    ensure(math.isfinite(increase), "nonfinite change")
    return increase <= LIMIT + 1e-12


def branch(lessons):
    ensure(
        len(lessons) == 4 and {item["kl"] for item in lessons} == {0, 0.5, 0.05, 0.005},
        "expected all four penalties",
    )
    eligible = [r for r in lessons if allowed(r["text_change"])]
    ensure(eligible, "no arithmetic candidate met the reading limit")
    return min(eligible, key=lambda r: (-r["proxy"], -r["gsm"], r["text"], r["name"]))


def plan():
    # Read only the frozen decisions and development measurements, never test scores.
    decision = read(finalists.DEST)
    ticket = read(selection.LOCAL)
    finalists.confirm(decision["roles"], ticket["roles"])
    parents = [r for r in decision["scratch"] if r["base"] == H]
    ensure(len(parents) == 1, "missing original H01 decision")
    primary = parents[0]
    combos = AUDIT / "joint" / (H + ".json")
    ensure(primary["joint"] == digest(combos), "changed primary combination")
    target = primary["combined"]
    math_run = branch(read(PENALTIES))
    ensure(math_run["parent"] == H and math_run["size"] == "expanded", "wrong arithmetic source")
    reuse = target["math_source"] == math_run["name"]
    if reuse:
        names = [r["name"] for r in read(combos)]
    else:
        names = ["reading-joint25", "reading-joint50", "reading-joint75"]
        ensure(not set(names).intersection(ticket["models"]), "extra blends cannot enter the frozen set")
    return dict(
        names=names,
        reuse=reuse,
        base=H,
        science=target["science_source"],
        math=math_run["name"],
        kl=math_run["kl"],
        penalties=digest(PENALTIES),
        shortlist=primary["shortlist"],
        joint=primary["joint"],
        finalists=digest(finalists.DEST),
        selection=digest(selection.LOCAL),
    )


def select(rows, expected):
    ensure({r["name"] for r in rows} == set(expected["names"]), "unexpected combinations")
    derived = {"science_delta", "proxy_delta", "deficit", "chosen", "perplexity_ratio", "eligible", "kl"}
    first = joint.choose([{k: v for k, v in r.items() if k not in derived} for r in rows])
    for r in first:
        ensure(
            r["base"] == expected["base"]
            and r["math_source"] == expected["math"]
            and r["science_source"] == expected["science"],
            "branches differ from the reading plan",
        )
        r["eligible"] = allowed(r["text_delta"])
        r["perplexity_ratio"] = math.exp(r["text_delta"])
        r["kl"] = expected["kl"]
    feasible = [r for r in first if r["eligible"]]
    winner = min(feasible, key=lambda r: (r["deficit"], r["text"], r["weight"]), default=None)
    return [dict(r, chosen=r is winner) for r in first]


def check(info):
    ensure(contrast("expanded", weaker=True) == read(PENALTIES), "arithmetic results changed")
    ensure(finalists.decide() == read(finalists.DEST), "changed main development choices")
    models = [joint.read_model(n) for n in info["names"]]
    return dict(plan=info, limit=0.05, rows=select(models, info))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    info = plan()
    print(info)
    if not args.check:
        return
    data = check(info)
    if DEST.is_file():
        ensure(read(DEST) == data, "changed reading results")
    else:
        write_json(DEST, data)
    for row in data["rows"]:
        print(
            row["name"],
            "chosen" if row["chosen"] else "",
            {
                s: round(row[s], 5)
                for s in ("weight", "perplexity_ratio", "science", "gsm", "proxy", "deficit")
            },
        )
    if not any(r["chosen"] for r in data["rows"]):
        print("All three combinations exceeded the reading limit.")


if __name__ == "__main__":
    main()
