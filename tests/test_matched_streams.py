from collections import Counter
import itertools
import random

import pytest

from climb.matched_streams import exact_subset, pair_lengths, WEIGHTS, PARTS
from climb.mix import quotas


def test_whole_documents_only():
    for m in range(1, 8):
        labels = [(i * i + 1, i) for i in range(1, m + 1)]
        achievable = {
            sum(v[0] for v in group) for k in range(1, m + 1) for group in itertools.combinations(labels, k)
        }
        for n in range(1, 1 + sum(x[0] for x in labels)):
            if n not in achievable:
                with pytest.raises(ValueError):
                    exact_subset(labels, n)
            else:
                a, b = exact_subset(labels, n)
                assert sum(v[0] for v in a) == n and set(a).isdisjoint(b)
                assert Counter(a + b) == Counter(labels)


def test_prefix_selection_and_second_pass():
    rng = random.Random(488)
    items = [(rng.randrange(5, 600), i) for i in range(3000)]
    a, last = exact_subset(items, 312_783)
    b, c = exact_subset(last, 490_000)
    assert sum(r[0] for r in a) == 312783
    assert sum(r[0] for r in b) == 490000
    assert Counter(a + b + c) == Counter(items)
    assert a[0] == items[0]
    assert exact_subset(items, 312783) == (a, last)


def test_match_lengths_repeatable_and_without_replacement():
    a = [(x, i) for i, x in enumerate([32, 32, 16, 24, 25])]
    b = [(x, i + 20) for i, x in enumerate([24, 18, 32, 32, 32, 16])]
    pairs = pair_lengths(a[:], b[:], 123)
    assert pairs == pair_lengths(a[:], b[:], 123)
    assert sorted(n for n, _, _ in pairs) == [16, 24, 32, 32]
    assert len({i for _, i, _ in pairs}) == len({j for _, _, j in pairs}) == 4
    for n, i, j in pairs:
        assert (n, i) in a and (n, j) in b


def test_pair_quota():
    assert sum(WEIGHTS.values()) == 100 and sum(PARTS) == 500_000_000
    a, b = [quotas(WEIGHTS, i) for i in PARTS]
    assert all(a[k] + b[k] == int(w * 5_000_000) for k, w in WEIGHTS.items())
