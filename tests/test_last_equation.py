import pytest

from climb.last_equation import examples, parse, summarize


def test_no_unchecked_or_composite_final_expressions():
    sample = [
        dict(question="how many", answer="<<8-4=4>> <<4*3=12>> #### 12"),
        dict(question="how many", answer="<<8-4=5>> <<4*3=12>> #### 12"),
        dict(question="how many", answer="<<8-4=4>> <<4*3=12>> #### 13"),
        dict(question="how many", answer="<<8-4+3=7>> #### 7"),
        dict(question="how many", answer="<<1.5*2=3>> #### 3"),
        dict(question="40 or 3", answer="<<12/4=3>> #### 3"),
    ]
    x, y = examples(sample)
    assert (x["id"], x["target"], x["seen"]) == (0, 12, 0)
    assert x["trace"].endswith("<think>\n8-4 = 4\n4*3 =")
    assert x["equation"].endswith("<think>\n4*3 =")
    assert (y["operation"], y["id"], y["seen"]) == ("divide", 5, 1)
    assert y["trace"] == y["equation"]


@pytest.mark.parametrize(
    "text",
    [
        "Answer 12",
        "12/4",
        "12 + 8",
        "12,23",
        "12e2",
        "12x",
        "12%",
        "12 × 2",
        "12.30.5",
        " = 12",
        "",
    ],
)
def test_first_number_only(text):
    assert parse(text, False) is None


def test_separator_required_at_limit():
    assert parse("12", True) is None
    assert parse("12", False) == 12
    assert parse("  1,200.00\n", True) == 1200
    assert parse("\n12</think>", True) == 12
    assert parse("12. We get 9.", False) == 12


def test_three_scores_stay_paired():
    class Fake:
        @staticmethod
        def decode(ids, **kwargs):
            return " ".join(str(i) for i in ids)

    items = [
        dict(id=1, target=12, operation="times", seen=0),
        dict(id=2, target=9, operation="plus", seen=1),
    ]
    natural = [None, dict(id=1, correct=0, valid=0), dict(id=2, correct=1, valid=1)]
    outputs = [
        dict(id=1, mode="trace", tokens=[12]),
        dict(id=1, mode="equation", tokens=[]),
        dict(id=2, mode="trace", tokens=[9]),
        dict(id=2, mode="equation", tokens=[8]),
    ]
    result = summarize(items, natural, outputs, Fake())
    assert result["groups"]["all"] == dict(
        n=2, original=1, original_invalid=1, equation=0, trace=2, equation_invalid=1, trace_invalid=0
    )
    assert result["groups"]["unseen"]["n"] == 1
    assert result["comparisons"]["trace_vs_original"]["delta"] == 0.5
    assert result["comparisons"]["trace_vs_equation"]["wins"] == 2
    with pytest.raises(ValueError, match="IDs"):
        summarize(items, natural, outputs[:-1], Fake())
    with pytest.raises(ValueError, match="IDs"):
        summarize(items, natural, outputs + [outputs[0]], Fake())
