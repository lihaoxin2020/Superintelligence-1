"""A separate, exact calculation path for decimal numbers in TinyGSM data.

Only the existing restricted syntax tree is traversed. Input programs are never run.
Convert bounded literal text to exact fractions and require every value to have a
terminating decimal expansion with at most four digits past the decimal point.
"""

import ast
import re
from fractions import Fraction

from climb.arithmetic_data import SPELLED, need, operation
from climb.prepare import normalize


def number(code, node):
    val = node.value
    if isinstance(val, int) and not isinstance(val, bool):
        need(0 <= val < 1_000_000, "constant")
        return Fraction(val)
    need(isinstance(val, float), "non-numeric")
    text = ast.get_source_segment(code, node)
    need(text and re.fullmatch(r"(?:[0-9]{1,6}\.[0-9]{0,4}|\.[0-9]{1,4})", text), "literal")
    return Fraction(text)


def format_number(value):
    need(0 <= value < 1_000_000, "size of result")
    scaled = value * 10000
    need(scaled.denominator == 1, "recurring or long decimal")
    a, b = divmod(int(scaled), 10000)
    return f"{a}.{b:04d}".rstrip("0").rstrip(".") if b else str(a)


def calculate(a, b, op):
    if isinstance(op, ast.Div):
        need(b > 0, "zero divisor")
        return a / b, "/"
    x, symbol = operation(a, b, op)
    return Fraction(x), symbol


def grounded(question, constants):
    """Each numeric mention has to be used as written or as an explicit percentage."""
    clean = re.sub(r"(?<=\d),(?=\d{3}\b)", "", normalize(question))
    need(
        not re.search(r"\d\s*/\s*\d|[-−]\s*\d|\d:\d|\d,\d|\d\.\d+\.?\d*\.\d|(?<!\d)\.\d", clean),
        "unsupported decimal context",
    )
    mentions = re.findall(r"([0-9]+(?:\.[0-9]+)?)(\s*(?:%|percent\b))?", clean)
    need(len(mentions) >= 2, "few numbers")
    raw = set()
    allowed = {Fraction(1)}
    for val, percent in mentions:
        need(re.fullmatch(r"\d{1,6}(?:\.\d{1,4})?", val), "unbounded input")
        literal = Fraction(val)
        raw.add(literal)
        choices = {literal}
        if percent:
            choices.add(literal / 100)
            allowed.add(Fraction(100))
        need(choices & constants, "unused number")
        allowed.update(choices)
    need(len(raw) >= 2, "few values")
    parts = set(re.findall(r"[a-z]+", clean))
    allowed.update(Fraction(i) for i, w in enumerate(SPELLED) if w in parts)
    if parts & {"twice", "double", "doubled", "half", "halves", "pair", "pairs"}:
        allowed.add(Fraction(2))
    if parts & {"half", "halves"}:
        allowed.add(Fraction(1, 2))
    if parts & {"quarter", "quarters"}:
        allowed.update([Fraction(1, 4), Fraction(4)])
    if parts & {"thrice", "triple", "tripled"}:
        allowed.add(Fraction(3))
    if parts & {"dozen", "dozens"}:
        allowed.add(Fraction(12))
    need(constants <= allowed, "unexplained constant")


def extract(question, code):
    from climb.arithmetic_data import parse_question, program

    cleaned = parse_question(question)
    steps, constants = program(code, question, decimals=True)
    need(isinstance(steps[-1].result, int), "fractional final answer")
    need(any("." in step.expression for step in steps), "integers only")
    grounded(cleaned, constants)
    return cleaned, steps
