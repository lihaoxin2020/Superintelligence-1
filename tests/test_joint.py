import pytest

from climb.joint import choose, development


def inputs():
    return [
        dict(
            name=f"m{i}",
            base="a",
            parameters=72_903_699,
            science_source="s",
            math_source="m",
            weight=w,
            original_science=0.59,
            original_proxy=0.24,
            original_gsm=0.32,
            science=s,
            proxy=p,
            gsm=g,
            text=t,
        )
        for i, (w, s, p, g, t) in enumerate(
            [
                (0.25, 0.55, 0.29, 0.33, 2.60),
                (0.5, 0.58, 0.23, 0.26, 2.62),
                (0.75, 0.60, 0.21, 0.41, 2.58),
            ]
        )
    ]


def test_minimax_and_held_out_criteria():
    before = inputs()
    table = choose(before[::-1])
    assert [r["chosen"] for r in table] == [False, True, False]
    assert [r["deficit"] for r in table] == pytest.approx([0.04, 0.01, 0.03])
    assert before == inputs()
    # Two candidates exceed both specialist scores. Break ties on text loss.
    before[1].update(proxy=0.30, science=0.63)
    before[2].update(proxy=0.24)
    assert [r["chosen"] for r in choose(before)] == [False, False, True]
    with pytest.raises(ValueError, match="unexpected"):
        development("a", "b", "-test", "science/score")


@pytest.mark.parametrize(
    "change",
    [
        dict(base="b"),
        dict(science_source="other"),
        dict(original_proxy=0.25),
        dict(weight=0.4),
        dict(gsm=-1.0),
        dict(text=float("nan")),
    ],
)
def test_enforce_same_branches_and_metrics(change):
    rows = inputs()
    rows[1].update(change)
    with pytest.raises(ValueError):
        choose(rows)
