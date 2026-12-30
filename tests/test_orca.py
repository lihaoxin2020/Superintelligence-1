import pytest

from climb.orca import parse

Q = "Sixteen tables have twelve chairs each. How many chairs are there in all?"


def test_last_equation_and_answer_agree():
    answer = "For all the chairs, 16 × 12 = 192 chairs.\n\nSo, there are 192 chairs."
    assert parse(Q, answer) == (Q, answer.replace("×", "*"), r"\boxed{192}")
    answer = "First calculate the amount, 16 * 120 = $1,920.\nTherefore, the total price is $1,920."
    assert parse(Q, answer)[2] == r"\boxed{1920}"


@pytest.mark.parametrize(
    "answer",
    [
        "16 * 12 = 191 chairs.\nSo, there are 191 chairs.",
        "16 * 12 = 192 chairs.\nSo, there are 19 chairs.",
        "16 * 12 = 192 chairs.\nSo, 16 tables have 192 chairs.",
        "16 * 12 = 192 chairs.\nThus, there are about 192 chairs.",
        "16 * 12 = 192 chairs.\nTherefore, there is a 192% increase.",
        "16 * 12 = 192 chairs.\nTherefore, the final answer is -192.",
        "x = 192 chairs.\nTherefore, there are 192 chairs.",
        "16 * 12 = 192 chairs.\nSo, there are 192.25 chairs.",
        "16 * 12 = 192 chairs.\nSo, there are 192/12 tables.",
        "16 * 12 = 192 chairs.",
    ],
)
def test_ambiguous_or_unsuitable_answer_is_dropped(answer):
    assert parse(Q, answer) is None
