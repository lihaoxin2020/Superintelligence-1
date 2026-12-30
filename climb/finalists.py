"""Select cross-parent finalists using the saved, verified development measurements."""

import argparse
import shlex

from climb import joint, selection, shortlist, trajectory
from climb.fetch import ROOT, digest
from climb.runtime import write_json
from climb.verify import ensure, read

AUDIT = ROOT / "audit"
DEST = AUDIT / "finalists.json"


def pick(rows):
    """Compare the within-parent winners. Keep both specialists independent of the blend."""
    ensure(rows and len({r["base"] for r in rows}) == len(rows), "expected distinct parents")
    scores = [r["combined"] for r in rows]
    best = max(r["science"] for r in scores)
    near = [r for r in scores if r["science"] >= best - 0.01 - 1e-12]

    def math_order(r):
        return (-r["proxy"], -r["gsm"], r["text"], r["name"])

    blend = min(near, key=math_order)
    math = min((r["math"] for r in rows), key=math_order)
    science = min((r["science"] for r in rows), key=lambda r: (-r["science"], r["text"], r["name"]))
    return dict(combined=blend["name"], science=science["name"], math=math["name"])


def family(parent):
    """Refuse a changed shortlist, new candidate or a different pair of specialists."""
    short = AUDIT / "shortlist" / (parent + ".json")
    path = AUDIT / "joint" / (parent + ".json")
    decision = shortlist.study(parent)
    ensure(decision == read(short), "shortlist changed")
    choices = decision["selection"]
    by_name = {r["name"]: r for r in decision["rows"]}
    saved = read(path)
    rows = joint.choose([joint.read_model(r["name"]) for r in saved])
    ensure(rows == saved, "combined results changed")
    selected = next(r for r in rows if r["chosen"])
    ensure(
        selected["base"] == parent
        and selected["math_source"] == choices["math"]
        and selected["science_source"] == choices["science"],
        "unexpected specialist sources",
    )
    return dict(
        base=parent,
        shortlist=digest(short),
        joint=digest(path),
        combined=selected,
        science=by_name[choices["top_science"]],
        math=by_name[choices["math"]],
    )


def roles(scratch, derivative):
    shared = dict(
        reference="released",
        scratch=scratch["combined"],
        derivative=derivative["combined"],
        scratch_math=scratch["math"],
        derivative_math=derivative["math"],
        derivative_science=derivative["science"],
    )
    # Only the public family had chat supervision before science training.
    return dict(choices={**shared, "scratch_science": scratch["science"]}, math=dict(shared))


def confirm(expected, actual):
    """Allow additional diagnostic roles, but keep all required entries and both shared models."""
    for suite, items in expected.items():
        for role, name in items.items():
            ensure(actual[suite].get(role) == name, f"unexpected {suite} {role} selection")


def decide():
    data = read(trajectory.DEST)
    ensure(data["continuations"], "both continuations required")
    scores = trajectory.select(data["points"][4], data["points"][5:])
    ensure(scores == data["selection"], "continuation decision changed")
    scratch = [family(trajectory.BASE)]
    if scores["winner"]:
        scratch.append(family(scores["winner"]))
    derivative = family("released")
    return dict(
        trajectory=digest(trajectory.DEST),
        scratch=scratch,
        derivative=derivative,
        roles=roles(pick(scratch), pick([derivative])),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check the frozen roles, ignoring test scores")
    args = parser.parse_args()
    result = decide()
    if DEST.exists():
        ensure(result == read(DEST), "development decision changed")
    else:
        ensure(not args.check and not selection.LOCAL.exists(), "record finalists before freezing")
        write_json(DEST, result)
    print("Finalists", digest(DEST))
    if args.check:
        confirm(result["roles"], read(selection.LOCAL)["roles"])
        print("Matched the frozen roles")
    else:
        pairs = [
            f"--{suite} {shlex.quote(role + '=' + name)}"
            for suite, entries in result["roles"].items()
            for role, name in entries.items()
        ]
        print("python -m climb.selection preview", *pairs)


if __name__ == "__main__":
    main()
