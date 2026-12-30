import pytest

from climb.arithmetic_data import Reject, answer, extract, grounded, program
from climb.equations import number

QUESTION = "Amy bought 12 boxes of 8 apples each. How many apples will remain after she gives 25 away?"
BODY = """
    nboxes = 12
    totalApples = nboxes * 8
    apples_left = totalApples - 25
    result = apples_left
    return result"""


def example(body=BODY, question=QUESTION):
    return f'def simple_math_problem() -> int:\n    """{question}"""' + body


def test_safe_chain():
    q, steps = extract(QUESTION, example())
    assert q == QUESTION
    assert answer(steps) == ("12*8 = 96\n96-25 = 71", r"\boxed{71}")
    assert answer(steps, named=True)[0] == "total apples = 12*8 = 96\napples left = 96-25 = 71"
    for step in steps:
        assert number(step.expression) == step.result
    assert program(example("\n    return 12 // 3"), QUESTION)[0][0].expression == "12/3"


@pytest.mark.parametrize(
    "body",
    [
        "return 12 // 5",
        "return 10 / 0",
        "return 2 ** 8",
        "return 2 - 7",
        "return (10**9999) + 3",
        "return 4 + True",
        "return 5 + 3.0",
        "return 6 + x",
        "return sum([12,8])",
        "import time\n    return 2+2",
        "x=4\n    x=2\n    return x+4",
        "x=4\n    return 8+5",
        "return 12+2\n    y=5",
        "while True:\n        pass\n    return 1+4",
        "return 8*1",
        "return 8+0",
        "return 1_000_001+4",
        "return 1_000*1_000",
    ],
)
def test_exclude_unusable_programs(body):
    with pytest.raises(Reject):
        program(example("\n    " + body), QUESTION)


def test_only_use_quantities_from_question():
    with pytest.raises(Reject, match="unexplained"):
        grounded(QUESTION, {8, 12, 25, 7})
    with pytest.raises(Reject, match="unused number"):
        grounded(QUESTION, {8, 12})
    grounded("What is 8 percent of 1,200?", {8, 1200, 100})
    grounded("What is twice the sum of 93 and 4?", {2, 93, 4})
    with pytest.raises(Reject, match="different"):
        extract(QUESTION.replace("apples", "rubies"), example())
    with pytest.raises(Reject, match="wording"):
        extract(QUESTION + " Why?", example())
    with pytest.raises(Reject, match="program"):
        extract(QUESTION, example() + "\nprint(1)")
