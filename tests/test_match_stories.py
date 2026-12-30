from collections import Counter

import numpy as np
import pytest

from climb.match_stories import Row, public_rows, select


def test_length_match_obeys_width_label_and_repeat_constraints():
    # The third example needs a repeat in its width group. Match the label
    # budget using another bin instead of truncating either sequence.
    rows = [
        Row("a", 1, 10, 4),
        Row("a", 3, 10, 4),
        Row("b", 6, 11, 5),
        Row("b", 9, 11, 8),
    ]
    lengths = np.array([10, 11, 10, 10], dtype="uint64")
    prompts = np.array([6, 5, 4, 5], dtype="uint16")
    picked = select(lengths, prompts, rows)
    assert select(lengths, prompts, rows) == picked
    assert [r.width for r in picked] == lengths.tolist()
    assert sum(r.prompt for r in picked) == 20
    assert picked[1] == rows[3]
    assert sorted(Counter(picked).values()) == [1, 1, 2]


def test_no_duplicate_short_fallback():
    x = np.array([10, 20, 30, 40], dtype="<u2")
    y = np.array([10, 30, 40], dtype="<u2")
    sources = {"gsm": [(x, 2)], "equations": [(x.copy(), 2), (y, 1)]}
    assert list(public_rows(sources)) == [Row("gsm", 0, 4, 2), Row("equations", 1, 3, 1)]


def test_no_padding_or_mask_changes_when_matching_fails():
    options = [Row("a", 1, 10, 2), Row("b", 2, 10, 6)]
    with pytest.raises(ValueError, match="no public"):
        select([11], [2], options)
    with pytest.raises(ValueError, match="label count"):
        select([10], [3], options)
    with pytest.raises(ValueError, match="lengths"):
        select([10], [], options)
