from collections import Counter

import numpy as np
import pytest

from climb.evidence import arrangement, compare, literal, paired_gain, subset_scores, summarize, variants


def example(text):
    return dict(
        support=text,
        question="Which planet?",
        distractor1="earth",
        distractor2="red dwarf",
        distractor3="dust",
        correct_answer="mars",
    )


def test_literal_matches_whole_words_not_fragments():
    assert literal("Earthly dusts and Marsupials.", ["earth", "dust", "mars", "!"]) == []
    assert literal("ＥＡＲＴＨ, a red-dwarf star.", ["earth", "red dwarf", "dwar", "star"]) == [0, 1, 3]


def test_table_preserves_answers_and_passage_multiset():
    rows = [example(s) for s in ["", "Mars!", "Mars!", "red dwarf and Mars", "other", "dust"]]
    items, group = variants(rows)
    assert group["groups"] == ["none", "one", "one", "several", "none", "one"]
    assert group["literal"] == [0.25, 1, 1, 0.5, 0.25, 0]
    values = subset_scores(group["literal"], group["groups"])
    assert values["all"] == dict(n=6, accuracy=0.5)
    assert values["one"]["accuracy"] == pytest.approx(2 / 3)
    old = items["original"]
    new = items["replaced"]
    assert group["order"][0] == 0
    assert Counter(x.contexts[0] for x in old) == Counter(x.contexts[0] for x in new)
    assert all(x.contexts[0] != y.contexts[0] for x, y in zip(old[1:], new[1:], strict=True))
    for i in range(len(rows)):
        for mode in ("replaced", "removed"):
            assert items[mode][i].label == old[i].label
            assert items[mode][i].endings == old[i].endings
        assert items["removed"][i].contexts[0] == "\nQuestion: Which planet?\nAnswer:"
    with pytest.raises(ValueError, match="permutation"):
        arrangement([example("only option")])


def test_paired_difference_keeps_all_four_answers_together():
    a = np.array([0, 1, 1, 0])
    b = np.array([1, 0, 0, 1])
    result = paired_gain(a, a, b, b)
    assert result["low"] == result["high"] == result["delta"] == 0
    d = compare({"original": [0, 0], "removed": [1, 1]}, {"original": [1, 1], "removed": [0, 0]})
    assert d["removed_difference_in_gains"]["delta"] == 2
    assert d["removed_difference_in_gains"]["low"] == 2
    scores = summarize(
        {"original": [{"acc": 0}, {"acc": 1}], "removed": [{"acc": 0}, {"acc": 0}]},
        dict(groups=["none", "one"]),
    )
    assert scores["removed/delta"] == -0.5
    assert scores["removed/losses"] == 1 and scores["removed/wins"] == 0
    assert scores["original/all"] == 0.5
