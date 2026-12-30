"""Extract small integer calculation chains from TinyGSM without executing its programs."""

import ast
import re
import warnings
from dataclasses import dataclass
from fractions import Fraction

from climb.prepare import RESERVED, normalize


class Reject(ValueError):
    """Reason for excluding an example."""


def need(condition, reason):
    if not condition:
        raise Reject(reason)


@dataclass(frozen=True)
class Trace:
    expression: str
    result: int | str
    label: str = ""


@dataclass(frozen=True)
class Value:
    n: int | Fraction
    constants: frozenset
    used: frozenset


def title(identifier):
    if not re.fullmatch(r"[a-zA-Z][a-zA-Z_]{1,39}", identifier):
        return ""
    name = " ".join(re.sub(r"(?<=[a-z])([A-Z])", r" \1", identifier.replace("_", " ")).lower().split())
    if len(name.split()) > 6 or name in ("res", "result", "ans", "num", "val", "var", "value"):
        return ""
    return name


def identifiers(name):
    need(isinstance(name, ast.Name) and re.fullmatch(r"[a-zA-Z][a-zA-Z_0-9]{0,60}", name.id), "name")
    return name.id


def operation(a, b, op):
    if isinstance(op, ast.Add):
        return a + b, "+"
    if isinstance(op, ast.Sub):
        return a - b, "-"
    if isinstance(op, ast.Mult):
        return a * b, "*"
    if isinstance(op, (ast.Div, ast.FloorDiv)):
        need(b > 0 and a % b == 0, "inexact division")
        return a // b, "/"
    raise Reject("operator")


def program(code, question, *, decimals=False, replace_literal=None):
    """Recognize assignments with no redefinition and a single return statement."""
    need(isinstance(code, str) and 0 < len(code) <= 3300, "size")
    if replace_literal is not None:
        need(
            not decimals
            and len(replace_literal) == 2
            and all(
                isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 1_000_000
                for v in replace_literal
            ),
            "integer substitution",
        )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(code)
    except (ValueError, SyntaxError, RecursionError, OverflowError) as exc:
        raise Reject("syntax") from exc
    need(len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef), "program")
    f = tree.body[0]
    need(
        f.name == "simple_math_problem"
        and not f.decorator_list
        and not list(ast.iter_child_nodes(f.args))
        and not getattr(f, "type_params", [])
        and (f.returns is None or (isinstance(f.returns, ast.Name) and f.returns.id in {"int", "float"}))
        and 2 <= len(f.body) <= 24
        and isinstance(f.body[-1], ast.Return),
        "function",
    )
    need(normalize(ast.get_docstring(f) or "") == normalize(question), "different question")
    if decimals:
        from climb.decimals import number, format_number, calculate

    steps = []
    env = {}

    def read(node, label="", depth=0):
        need(depth <= 8, "depth")
        if isinstance(node, ast.Constant):
            if decimals:
                n = number(code, node)
                return Value(n, frozenset([n]), frozenset())
            need(
                isinstance(node.value, int)
                and not isinstance(node.value, bool)
                and 0 <= node.value < 1_000_000,
                "constant",
            )
            n = node.value
            if replace_literal is not None and n == replace_literal[0]:
                n = replace_literal[1]
            return Value(n, frozenset([n]), frozenset())
        if isinstance(node, ast.Name):
            key = identifiers(node)
            need(key in env, "unknown")
            x = env[key]
            return Value(x.n, x.constants, x.used | {key})
        need(isinstance(node, ast.BinOp), "expression")
        left = read(node.left, depth=depth + 1)
        right = read(node.right, depth=depth + 1)
        result, symbol = (calculate if decimals else operation)(left.n, right.n, node.op)
        need(0 <= result < 1_000_000, "result")
        need(left.n > 0 and right.n > 0, "zero operand")
        need(symbol not in "*/" or (right.n != 1 and (symbol == "/" or left.n != 1)), "identity")
        if decimals:
            expression = format_number(left.n) + symbol + format_number(right.n)
            literal = format_number(result)
            value = int(result) if result.denominator == 1 else literal
        else:
            expression = f"{left.n}{symbol}{right.n}"
            value = result
        steps.append(Trace(expression, value, title(label)))
        return Value(result, left.constants | right.constants, left.used | right.used)

    for stmt in f.body[1:-1]:
        need(isinstance(stmt, ast.Assign) and len(stmt.targets) == 1, "statement")
        key = identifiers(stmt.targets[0])
        need(key not in env, "reassigned")
        env[key] = read(stmt.value, key)
    final = read(f.body[-1].value)
    need(final.used == env.keys(), "unused")
    if decimals:
        need(final.n.denominator == 1, "fractional final answer")
    need(1 <= len(steps) <= 7 and final.n > 0 and steps[-1].result == final.n, "answer")
    return steps, final.constants


SPELLED = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
NUMERIC = re.compile(r"\d+")


def grounded(q, constants):
    clean = re.sub(r"(?<=\d),(?=\d{3}\b)", "", normalize(q))
    need(not re.search(r"\d\.\d|\d\s*/\s*\d|[-−]\s*\d|\d:\d", clean), "unsupported number")
    digits = set(map(int, NUMERIC.findall(clean)))
    need(2 <= len(digits) and digits <= constants, "unused number")
    words = set(re.findall(r"[a-z]+", clean))
    allowed = digits | {1} | {i for i, w in enumerate(SPELLED) if w in words}
    if words & {"twice", "double", "doubled", "half", "halves", "pair", "pairs"}:
        allowed.add(2)
    if words & {"thrice", "triple", "tripled"}:
        allowed.add(3)
    if words & {"dozen", "dozens"}:
        allowed.add(12)
    if "percent" in words or "%" in clean:
        allowed.add(100)
    need(constants <= allowed, "unexplained constant")


def parse_question(q):
    need(isinstance(q, str) and 15 <= len(q.split()) <= 105, "question length")
    question = re.sub(r"^(?:Student|Problem|Question)\s*:\s*", "", " ".join(q.split()), flags=re.I)
    need(
        question.endswith("?")
        and question.count("?") == 1
        and not re.search(
            r"[:{}\[\]<>\\]|(?:^|\s)(?:python|possible questions|answer is|explain|student|program|equation|solve for|rounded|nearest|approximately|remainder)\b",
            question,
            re.I,
        ),
        "question wording",
    )
    need(not any(t in question for t in RESERVED), "special")
    return question


def extract(q, code):
    question = parse_question(q)
    steps, constants = program(code, q)
    grounded(question, constants)
    return question, steps


def answer(steps, named=False):
    lines = []
    for step in steps:
        prefix = f"{step.label} = " if named and step.label else ""
        lines.append(f"{prefix}{step.expression} = {step.result}")
    return "\n".join(lines), "\\boxed{" + str(steps[-1].result) + "}"
