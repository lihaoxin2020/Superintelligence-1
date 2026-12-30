"""Keep a TinyGSM template and token layout while changing just one quantity."""

import ast
from collections import Counter
from dataclasses import dataclass
import random
import re
import warnings

from climb.arithmetic_data import Reject, Trace, grounded, program, SPELLED

EXCLUDED = re.compile(
    r"[%:¼½¾]|[0-9][.,][0-9]|[0-9]\s*/\s*[0-9]|[0-9][a-z]|[a-z][0-9]|"
    r"\b(?:percent\w*|minutes?|hours?|seconds?|months?|weeks?|years?|calendars?|clocks?|days?|pairs?|"
    r"decades?|centur\w*|multiples?|dozens?|quarters?|age[ds]?|yesterday|fractions?|midnight|noon|"
    r"conver\w*|approximately|round(?:ed|ing)?|inch(?:es)?|feet|foot|thousand|million|billion|"
    r"half|halves|twice|double|triple|ratio|rectangle|square|triangle|perimeter|area)\b",
    re.I,
)
DIGITS = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class Alternative:
    question: str
    steps: list[Trace]
    old: int
    new: int


def guarded_numbers(question):
    """Only unambiguous, standalone decimal integers, away from 0 and 1."""
    if EXCLUDED.search(question) or not question.isascii():
        return []
    groups = DIGITS.findall(question)
    if any((len(n) > 1 and n.startswith("0")) or len(n) > 3 for n in groups):
        return []
    numbers = Counter(map(int, groups))
    words = set(re.findall("[a-z]+", question.lower()))
    return [
        i
        for i, c in numbers.items()
        if c == 1 and 3 <= i <= 999 and (i >= len(SPELLED) or SPELLED[i] not in words)
    ]


def digit_aligned(a, b, digits):
    return len(a) == len(b) and all(
        x == y or (x in digits and y in digits) for x, y in zip(a, b, strict=True)
    )


def proposed_literals(text, code, seed):
    choices = guarded_numbers(text)
    if not choices:
        return []
    # Inspect only integer syntax in an already accepted, single-function program.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(code)
    numbers = Counter(
        t.value
        for t in ast.walk(tree)
        if isinstance(t, ast.Constant) and isinstance(t.value, int) and not isinstance(t.value, bool)
    )
    rng = random.Random(seed)
    attempts = []
    for old in choices:
        if numbers[old] != 1:
            continue
        # Keep the same relative ordering for every pair of literal quantities.
        span = max(4, old // 3)
        lo = max(
            3, 10 ** (len(str(old)) - 1), old - span, 1 + max((i for i in numbers if i < old), default=0)
        )
        hi = min(
            999, 10 ** len(str(old)) - 1, old + span, min((i for i in numbers if i > old), default=1000) - 1
        )
        values = [v for v in range(lo, hi + 1) if v != old]
        rng.shuffle(values)
        attempts.extend((old, v) for v in values[:12])
    rng.shuffle(attempts)
    return attempts[:24]


def candidates(question, code, before, seed, *, raw_question=None, limit=3):
    """Re-run the same restricted grammar with one different constant.

    Start from the literal in the source tree even when an intermediate result
    happens to equal it. Each alternative must have a different answer.
    """
    seen = {before[-1].result}
    for old, new in proposed_literals(question, code, seed):
        q, count = re.subn(rf"(?<![0-9]){old}(?![0-9])", str(new), question)
        if count != 1:
            continue
        try:
            revised, constants = program(code, raw_question or question, replace_literal=(old, new))
            grounded(q, constants)
        except Reject:
            continue
        if revised[-1].result in seen:
            continue
        if not all(
            x.label == y.label
            and y.result > 0
            and DIGITS.sub(lambda a: "#" * len(a[0]), x.expression)
            == DIGITS.sub(lambda a: "#" * len(a[0]), y.expression)
            and len(str(x.result)) == len(str(y.result))
            for x, y in zip(before, revised, strict=True)
        ):
            continue
        yield Alternative(q, revised, old, new)
        seen.add(revised[-1].result)
        if len(seen) == limit + 1:
            return
