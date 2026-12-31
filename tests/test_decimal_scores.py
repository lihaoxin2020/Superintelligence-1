from climb.decimal_scores import fractional, breakdown
import pytest


def test_grouping_uses_question_only_and_keeps_all_predictions():
    for q in (
        "35 percent",
        "$2.25",
        "1 / 3 cup",
        ".25 gallons",
        "3½",
        "15% off",
        "two-thirds",
        "HALVES",
        "quarter",
    ):
        assert fractional(q)
    for q in ("13 books, 2 pens", "A quarterback", "A percentile", "After 3. How many?"):
        assert not fractional(q)
    items = [("one half", "7"), ("1/2", "7"), ("other", "1.3"), ("whole", "15%")]
    a, b = [[dict(id=i, correct=v) for i, v in enumerate(xs)] for xs in ([1, 0, 0, 1], [1, 1, 0, 0])]
    stats = breakdown(items, a, b)
    assert stats["mentioned"]["n"] == 2
    assert stats["other"]["losses"] == 1
    assert stats["interaction"]["delta"] == 1
    assert breakdown(items, b, a)["interaction"]["delta"] == -1
    with pytest.raises(ValueError):
        breakdown(items, a, b[::-1])
    with pytest.raises(ValueError):
        breakdown(items, a, b[:2])


def test_removal_keeps_original_row_alignment_and_rejects_an_empty_stratum():
    items = [("half an hour", "1"), ("5%", "1"), ("two books", "1"), ("one mile", "5")]
    a, b = [[dict(id=i, correct=v) for i, v in enumerate(xs)] for xs in ([1, 0, 1, 0], [0, 1, 0, 1])]
    result = breakdown(items, a, b, excluded=[0, 3])
    assert result["mentioned"]["wins"] == 1 and result["other"]["losses"] == 1
    assert result["interaction"]["delta"] == 2
    for bad in ([0, 0], [1, 4], [-1]):
        with pytest.raises(ValueError, match="exclusions"):
            breakdown(items, a, b, excluded=bad)
    with pytest.raises(ValueError, match="empty"):
        breakdown(items, a, b, excluded=[0, 1])
