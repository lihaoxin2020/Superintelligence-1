"""Content analysis checks, including documents split by update boundaries."""

from collections import Counter

import numpy as np
import pytest

from climb.spikes import EOS, describe, fourgram_repeat, largest, rank


def test_half_open_edges_and_ties():
    edges = np.array([0, 5, 8, 12, 20])
    for left, right, sizes, first, top in [
        (0, 5, [5], 0, 0),
        (2, 8, [3, 3], 0, 0),
        (5, 12, [3, 4], 1, 2),
        (9, 15, [3, 3], 2, 2),
        (10, 20, [2, 8], 2, 3),
    ]:
        i, counts, doc = largest(edges, left, right)
        assert (i, doc) == (first, top) and counts.tolist() == sizes
    with pytest.raises(ValueError, match="extent"):
        largest(edges, 0, 21)


def test_repeats_and_boundaries():
    rng = np.random.default_rng(73)
    for n in (0, 1, 3, 4, 5, 12, 1023):
        for vocab in ((3,), (32001, 17, 0, EOS, 0, 17), (260, 516, 9, 10)):
            x = rng.choice(vocab, size=n).astype("<u2")
            q = Counter(tuple(x[i : i + 4]) for i in range(n - 3) if EOS not in x[i : i + 4])
            assert fourgram_repeat(x) == (sum(q.values()) - len(q), sum(q.values()))


def test_count_by_input_and_nonterminal():
    t = np.array([1, 1, 1, EOS, 3, 3, 4, 4, 4, EOS, 5, 5, EOS, EOS], dtype="<u2")
    b = np.zeros(EOS + 1, dtype=bool)
    b[3] = True
    r = describe(t, np.array([0, 4, 10, 13]), ["x", "y", "x"], b, 1, 12)
    assert r["sources"] == {"x": 5, "y": 6} and r["tokens"] == 11
    assert (r["top"], r["top_start"], r["top_end"]) == (1, 4, 10)
    assert r["labels"] == 9 and r["byte_share"] == 2 / 9 and r["max_id_share"] == 3 / 9
    assert r["max_id"] == 4 and r["top_share"] == 6 / 11
    assert rank([3.0, 2.0, 3.0, 4.0], 3.0) == 2
