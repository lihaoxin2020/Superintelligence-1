"""Check every equation in plain numeric development answers, independently of task accuracy."""
import ast
import json
import re
from fractions import Fraction

from climb.fetch import ROOT, digest
from climb.math_changes import SETS, checked_scores, read

KINDS = ("balanced", "unequal", "different", "other")
DECIMAL = r"-?[0-9]{1,100}(?:\.[0-9]{1,100})?"
FORM = re.compile(r"<think>\s*(.*?)\s*</think>\s*\\boxed\{(" + DECIMAL + r")\}", re.S)
EQUATION = re.compile(r"([0-9.+*/() -]{1,100})\s*=\s*(" + DECIMAL + r")")
GROUPS = ("both", "new", "lost", "neither")


def classify(text):
    """Only arithmetic consistency. There is no check of the reasoning or choice of inputs."""
    from climb.equations import number

    form = FORM.fullmatch(text.strip())
    if not form or not form[1].strip():
        return "other"
    ok = True
    for line in form[1].splitlines():
        eq = EQUATION.fullmatch(line.strip())
        if not eq:
            return "other"
        lhs, rhs = eq[1].strip(), Fraction(eq[2])
        try:
            root = ast.parse(lhs, mode="eval").body
            if not isinstance(root, ast.BinOp) or not all(
                isinstance(
                    n, (ast.Constant, ast.UnaryOp, ast.USub, ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div)
                )
                for n in ast.walk(root)
            ):
                return "other"
            ok &= number(lhs) == rhs
        except ZeroDivisionError:
            ok = False
        except (ValueError, SyntaxError):
            return "other"
    if not ok:
        return "unequal"
    return "balanced" if rhs == Fraction(form[2]) else "different"


def tally(records):
    counts = {kind + "_" + outcome: 0 for kind in KINDS for outcome in ("right", "wrong")}
    for kind, hit in records:
        if kind not in KINDS or hit not in (0, 1):
            raise ValueError("bad result")
        counts[kind + ("_right" if hit else "_wrong")] += 1
    return dict(n=len(records), correct=sum(r[1] for r in records), **counts)


def contrast(left, right):
    """Count the answers gained and lost, allowing consistency to change."""
    counts = {g + "_" + k: 0 for g in GROUPS for k in ("n", "gains", "losses")}
    delta = 0
    for (a, x), (b, y) in zip(left, right, strict=True):
        name = GROUPS[2 * (b != "balanced") + (a != "balanced")]
        counts[name + "_n"] += 1
        counts[name + "_gains"] += int(y > x)
        counts[name + "_losses"] += int(y < x)
        delta += y - x
    return dict(n=len(left), delta=delta, **counts)


def checked(name, sha, suite, task):
    folder = ROOT / "runs" / (name + "-math-" + suite)
    rows, codec = checked_scores(ROOT, folder, task, suite)
    proof = read(ROOT / "audit" / "math-development" / (name + ".json"))[task]
    path = folder / (task + "-outputs.jsonl")
    if (
        proof["model"] != sha
        or proof["outputs"] != digest(path)
        or read(folder / "run.json")["config"]["model"]["sha256"] != sha
    ):
        raise ValueError("changed model or responses")
    items = [json.loads(line) for line in path.read_text().splitlines()]
    text = {r["id"]: r["completion"] for r in items}
    if (
        len(items) != len(rows)
        or set(text) != set(range(len(rows)))
        or any(i != r["id"] for i, r in enumerate(rows))
    ):
        raise ValueError("mismatched outputs")
    return codec, [(classify(text[r["id"]]), r["correct"]) for r in rows]


def compare():
    """Use all matched plain lessons plus the longer practice on H01. Development only."""
    from climb.arithmetic_ladder import PARENTS
    from climb.lessons import lesson

    inputs = read(ROOT / "audit" / "arithmetic_ladder.json")
    names = [r["name"] for r in inputs]
    if len(names) != 9 or set(names) != set(PARENTS) | {"h-tiny-plain"}:
        raise ValueError("expected matched plain practice models")
    inputs.append(lesson("h-tiny-fresh")[0])
    pairs = [
        ("zero-practice", "a01-practice"),
        ("zero-practice", "h-tiny-plain"),
        ("a01-practice", "k01-practice"),
        ("k01-practice", "h-tiny-plain"),
        ("h-tiny-plain", "h-tiny-fresh"),
        ("r-practice", "r-practice-low"),
    ]
    counts, changes = [], []
    for suite, task in SETS.values():
        outcomes = {}
        previous = None
        for r in inputs:
            name = r["name"]
            settings, vals = checked(name, r["sha256"], suite, task)
            if outcomes and settings != previous:
                raise ValueError("different development settings")
            previous = settings
            summary = tally(vals)
            key = "gsm" if suite == "dev" else "proxy"
            if (
                summary["n"] != (512 if suite == "dev" else 1024)
                or summary["correct"] / summary["n"] != r[key]
            ):
                raise ValueError("development score disagreement")
            counts.append(dict(name=name, sha256=r["sha256"], task=task, **summary))
            outcomes[name] = vals
        for x, y in pairs:
            changes.append(dict(reference=x, candidate=y, task=task, **contrast(outcomes[x], outcomes[y])))
    return dict(counts=counts, changes=changes)


if __name__ == "__main__":
    from climb.runtime import write_json

    results = compare()
    write_json(ROOT / "audit" / "trace_checks.json", results)
    for category in results.values():
        for record in category:
            print(record)
