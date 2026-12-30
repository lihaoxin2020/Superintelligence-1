from fractions import Fraction

import pytest

from climb.arithmetic_data import Reject, answer
from climb.decimals import extract, format_number, grounded


def chain(prompt, body):
    return extract(prompt, 'def simple_math_problem():\n    """' + prompt + '"""\n    ' + body)[1]


def test_percent_exact_fraction_and_cash():
    q = "At a shop John buys a book for 80 dollars. What is the price after a 15% discount?"
    assert answer(chain(q, "saved = 80 * 0.15\n    return 80 - saved"), named=True) == (
        "saved = 80*0.15 = 12\n80-12 = 68",
        r"\boxed{68}",
    )
    q = "What is the total amount in dollars to purchase 8 pencils that each cost 1.25 dollars at the store?"
    assert answer(chain(q, "return 8 * 1.25")) == ("8*1.25 = 10", r"\boxed{10}")
    q = "Jack paid 15 dollars for 6 identical items yesterday. How much will he pay for 20 of them today?"
    s = chain(q, "per_item = 15 / 6\n    return per_item * 20")
    assert answer(s) == ("15/6 = 2.5\n2.5*20 = 50", r"\boxed{50}")
    assert format_number(Fraction(7, 10000)) == "0.0007"
    assert format_number(Fraction(1, 10) * 10) == "1"
    assert format_number(Fraction(15882, 100)) == "158.82"


@pytest.mark.parametrize(
    "expression",
    [
        "20 * 1.3",
        "20 * 1.25 + 2",
        "(20 / 3) * 3",
        "20 // 1.3",
        "1.25+20",
        "1.25**20",
        "20*1.25000",
        "20*1.25e0",
        "20*float(1.25)",
        "20 * True",
        "20 * 1.25 + f()",
        "20 * 1.25 - 25",
    ],
)
def test_bad_quantities_unbounded_or_unavailable_operators(expression):
    q = "What is the total amount in dollars to purchase 20 pencils that each cost 1.25 dollars at the store?"
    with pytest.raises(Reject):
        chain(q, "return " + expression)


def test_decimal_guard_rejects_inexact_floor_unused_values_and_ordinary_programs():
    q = "Jack paid 15 dollars for 6 identical items yesterday. How much will he pay for 20 of them today?"
    with pytest.raises(Reject):
        chain(q, "return (15 // 6)*20")
    with pytest.raises(Reject):
        chain(q, "return (15 + 6)*20")
    with pytest.raises(Reject):
        chain(q, "return 0.15*20")
    with pytest.raises(Reject):
        grounded("I need 10% of 12 dollars", {Fraction(1, 5), 12})
    grounded("I need 10% of 12 dollars", {Fraction(1, 10), 12})
    grounded("I need a quarter of the sum of 12 and 16 dollars", {Fraction(1, 4), 12, 16})
    with pytest.raises(Reject):
        format_number(Fraction(1, 3))
