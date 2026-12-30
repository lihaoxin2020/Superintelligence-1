import pytest
from climb.math_extra import easy_checks, number_list, meta_solution
from climb.instruction import identity
from climb.adapt_data import get_sources


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Ada has 7 + 8 = 15 shells and 2 × 5 = 10 bags.", (2, 0)),
        ("The sum is 2+2=5.", (1, 1)),
        ("The total is 7 - 9 = -2.", (1, 0)),
        ("3 + 4 * 7 = 31", (0, 0)),
        ("They used 3 / 0 = 2.", (1, 1)),
        ("The estimate is 8 / 3 = 2.67 cups.", (0, 0)),
        ("1,200 ÷ 6 = 200", (1, 0)),
        ("The total 3.50 + 2.00 = 5.50.", (1, 0)),
    ],
)
def test_arithmetic_spot_checks(text, expected):
    assert easy_checks(text) == expected


def test_rephrased_requires_matching_parent_answer_and_numbers():
    orig = "A child picks 4 red and 8 green apples. How many?"
    q = "Ada found 8 green and 4 red apples. How many in all?"
    truth = {identity(orig): "12"}
    row = dict(
        type="GSM_Rephrased",
        original_question=orig,
        query=q,
        response="There are 8 + 4 = 12 apples. #### 12\nThe answer is: 12",
    )
    assert number_list(q) == number_list(orig)
    assert meta_solution(row, truth)[0] == q
    assert meta_solution(row, {}) is None
    assert meta_solution(dict(row, query=q.replace("4", "5")), truth) is None
    assert meta_solution(dict(row, response=row["response"].replace("#### 12", "#### 13")), truth) is None
    assert meta_solution(dict(row, response=row["response"] + "1"), truth) is None
    assert meta_solution(dict(row, query=orig), truth) is None


def test_no_cross_task_pools():
    with pytest.raises(ValueError):
        get_sources("science", "agreed")
    with pytest.raises(ValueError):
        get_sources("math", "arc_easy")
