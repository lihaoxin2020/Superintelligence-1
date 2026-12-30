from fractions import Fraction

import pytest

from climb.diagnose import repeated, stats
from climb.equations import equations, number


def test_equation_fallback_and_exact_rationals():
    assert number("0.1+0.2") == Fraction(3, 10)
    assert equations("First <<5*4=20>>20, then <<(20-2)/2=9>>9\n#### 9") == "5*4 = 20\n(20-2)/2 = 9"
    assert equations("<<100*20=2000>>\n#### 2,000") == "100*20 = 2000"
    for trace in (
        "<<2*3=5>>6\n#### 5",
        "<<5/0=9>>\n#### 9",
        "<<10/3=3.33>>\n#### 3.33",
        "<<1+2=3>>\n#### 4",
        "none####2",
        "<<x=9>>\n#### 9",
        "<<1+1=2>> <<\n#### 2",
    ):
        assert equations(trace) is None
    for expr in ("4**2", "3//2", "abs(2)", "[2]", "2%10"):
        with pytest.raises(ValueError):
            number(expr)


def test_repetition_and_equations_are_diagnostics():
    phrase = "one two three four five six seven eight "
    assert not repeated(phrase * 3) and repeated(phrase * 4)
    rows = [dict(id=0, correct=0, valid=0, at_limit=1), dict(id=1, correct=1, valid=1, at_limit=0)]
    results = stats(rows, [dict(id=1, completion="3 * 3 = 10"), dict(id=0, completion=phrase * 5)])
    assert results["correct_but_flagged"] == results["invalid_repeated"] == 1
    with pytest.raises(ValueError, match="missing outputs"):
        stats(rows, [])
