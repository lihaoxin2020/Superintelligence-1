from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from climb.mixed_practice import assign, groups


def test_split_is_complementary_even_for_odd_groups():
    left = {(0, 1): [0, 1, 2], (1, 3): [3, 4, 5, 6], (2, 2): [7]}
    right = {(2, 2): [7], (0, 1): [0, 1, 2], (1, 3): [3, 4, 5, 6]}
    a, b = assign(left, right)
    assert assign(right, left) == [a, b]
    assert len(a) == len(b) == 8 and not set(a).intersection(b)
    for side in (a, b):
        assert Counter(k for k, _ in side) == {"integer": 4, "decimal": 4}
        for values in left.values():
            entries = [k for k, i in side if i in values]
            assert len(entries) == len(values)
            assert abs(entries.count("integer") - entries.count("decimal")) <= 1
    with pytest.raises(ValueError, match="different task counts"):
        assign(left, {**right, (0, 1): [0]})
    with pytest.raises(ValueError, match="duplicate"):
        assign(left, {**right, (2, 2): [4]})
    with pytest.raises(ValueError, match="evenly"):
        assign({0: [0]}, {0: [0]})


def test_groups_use_only_the_assistant_tokens_and_check_each_shard():
    tok = SimpleNamespace(decode=lambda xs, **kw: "".join(map(chr, xs)))
    records = [(np.array([ord(x) for x in s]), 1) for s in ["=2+2 = 4", "=4/2 = 2\n2+1 = 3", "=2+1 = 3"]]
    counts = [{"1": 1, "2": 1}, {"1": 1, "2": 0}]
    assert groups(records, tok, counts) == {(0, 1): [0], (0, 2): [1], (1, 1): [2]}
    with pytest.raises(ValueError, match="distribution"):
        groups(records[::-1][:1] + records[:1] + records[1:2], tok, counts)
    with pytest.raises(ValueError, match="missing"):
        groups(records, tok, counts[:1])


def test_four_fits_require_the_same_training_settings_and_total_token_counts():
    from climb.mixed_practice import check_runs

    fits = []
    for key, count in zip(("integer", "decimal", "mixed_a", "mixed_b"), (140, 160, 151, 149), strict=True):
        data = f"tiny_{key}_plain"
        row = dict(name="h-" + key.replace("_", "-"), parent="h-tiny-fresh", labels=count, inputs=count * 2)
        cfg = dict(
            lr=0.00005,
            pools="equations*2,agreed,rephrased_equations," + data,
            datasets={data: count, "agreed": 123},
            initial="parent",
            steps=count,
        )
        fits.append((row, cfg))
    check_runs(fits)
    fits[-1][0]["inputs"] += 1
    with pytest.raises(ValueError, match="budgets"):
        check_runs(fits)
    fits[-1][0]["inputs"] -= 1
    fits[-1][1]["datasets"]["agreed"] = 12
    with pytest.raises(ValueError, match="shared"):
        check_runs(fits)
