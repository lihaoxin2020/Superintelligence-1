import math

import numpy as np
import pytest
import torch

from climb.architecture import PairLookup, SLOTS, pair_slots
from climb.pair_usage import BINS, bin_indices, histogram, stratify, table_usage, valid_pairs


def test_lookups_ignore_context_boundaries_and_eos():
    x = np.array([1, 2, 3, 6, 4, 3, 6, 1, 2, 3, 4, 6, 6, 3, 4, 3], dtype=np.uint16)
    rows, ids = valid_pairs(x, 4, 6)
    assert rows.tolist() == [1, 2, 5, 9, 10, 14, 15]
    assert ids.tolist() == [8, 15, 27, 15, 22, 22, 27]
    counts, n = histogram(x, 4, 6)
    assert n == 7 and counts[15] == 2 and counts[27] == 2 and counts[22] == 2
    usage = table_usage(counts, 6)
    assert usage["unique_pairs"] == 4 and usage["unique_row_combinations"] == 4
    assert all(t["positions"] == 7 for t in usage["tables"])
    assert bin_indices(np.array([3, 2, 3, 6, 1], dtype=np.uint16), counts, 4, 6).tolist() == [
        0,
        1,
        2,
        -1,
        0,
    ]
    with pytest.raises(ValueError):
        valid_pairs(np.array([7]), 4, 6)


def test_joint_address_distinguishes_all_vocab_pairs():
    # A unit determinant modulo SLOTS gives a bijection on the full square.
    assert SLOTS > 32000 and math.gcd(1000002 * 130363 - 7919 * 46337, SLOTS) == 1


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_active_pair_indexes_match_model_even_for_high_ids(dtype):
    x = np.array([31999, 31000, 500, 1234, 6789], dtype=np.uint16)
    rows, ids = valid_pairs(x)
    a, b = pair_slots(ids // 32000, ids % 32000)
    assert (a < SLOTS).all() and (b < SLOTS).all()
    m = PairLookup(8)
    ids_seen = []

    def inspect(layer, args):
        ids_seen.append(args[0].tolist()[0])

    m.emb_a.register_forward_pre_hook(inspect)
    m.emb_b.register_forward_pre_hook(inspect)
    m(torch.tensor(x.astype(np.int64), dtype=dtype)[None])
    assert np.array_equal(a, np.array(ids_seen[0])[rows])
    assert np.array_equal(b, np.array(ids_seen[1])[rows])
    assert int(a[0]) == (31999 * 1000002 + 31000 * 7919) % SLOTS
    assert int(b[0]) == (31999 * 46337 + 31000 * 130363) % SLOTS


def test_stratified_rates_reconstruct_overall_delta():
    group = np.array([0, 1, 2, -1, 3, 4, 5, 2] * 3)
    a = (group >= 0) * 2.0
    b = (group >= 0) * (2.0 + group / 10)
    results = stratify({"x": a}, {"x": b}, {"x": group}, reps=50, block=8)["x"]
    assert set(results) == set(BINS)
    assert results["unseen"]["delta"] == pytest.approx(0.1)
    delta = sum(v["delta"] * v["labels"] for v in results.values())
    assert delta == pytest.approx((b - a).sum())
    b[3] = 2
    with pytest.raises(ValueError, match="ignored"):
        stratify({"x": a}, {"x": b}, {"x": group}, block=8)
