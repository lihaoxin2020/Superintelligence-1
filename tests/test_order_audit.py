import numpy as np
import pytest

from climb.order_audit import describe, permutation, source_ids, trace


def brute_force(sizes, order, keys, context, window):
    # Enumerate every valid next-token label using (document, offset) as its identity.
    def visible(indices):
        prefix = {}
        p = 0
        for i in indices:
            for j in range(sizes[i] - 1):
                prefix[(i, j)] = min(j + 1, p % context + 1, window)
                p += 1
            p += 1
        return prefix

    a = visible(range(len(order)))
    b = visible(order)
    assert a.keys() == b.keys()
    stats = {}
    for name in [*np.unique(keys), "all"]:
        picked = [idx for idx in a if name == "all" or keys[idx[0]] == name]
        if picked:
            stats[name] = (
                len(picked),
                sum(a[idx] for idx in picked),
                sum(b[idx] for idx in picked),
                sum(b[idx] < a[idx] for idx in picked),
                sum(b[idx] > a[idx] for idx in picked),
                sum(b[idx] == a[idx] for idx in picked),
            )
    return stats


def test_all_prefix_lengths_against_enumeration():
    rng = np.random.default_rng(98)
    for context in (1, 2, 5, 17, 45, 2048):
        for sizes in ([1, 1, 2], [8, 6, 10, 2], [23, 3, 1, 70, 4098], rng.integers(1, 50, 15)):
            order = rng.permutation(len(sizes))
            keys = np.array(["a", "b", "c"])[np.arange(len(sizes)) % 3]
            edges = np.r_[0, np.cumsum(sizes)]
            for window in (1, max(1, context // 2), context):
                got = describe(edges, order, keys, context, (window,))
                fields = ("labels", "original_sum", "shuffled_sum", "shorter", "longer", "equal")
                actual = {row["source"]: tuple(row[k] for k in fields) for row in got}
                assert actual == brute_force(sizes, order, keys, context, window)


def test_trace_splits_documents_and_preserves_totals():
    edges = np.array([0, 3, 5, 12])
    order = np.array([2, 0, 1])
    source = np.array(["a", "b", "a"])
    rows = trace(edges, order, source, [4, 6, 8, 12])
    assert [r["positions"] for r in rows if r["source"] == "b"] == [1, 1, 0, 0, 0, 0, 0, 2]
    with pytest.raises(ValueError, match="permutation"):
        permutation(edges, np.array([1, 0, 0]))
    with pytest.raises(ValueError, match="checkpoints"):
        trace(edges, order, source, [5, 5])


def test_sampler_requires_agreement_per_phase():
    stage = dict(weights={"x": 1.0}, documents={"x": 2}, tokens=5, realized={"x": 5})
    meta = dict(mode="document", seed=2, phases=[stage, stage])
    assert source_ids(meta, np.array([0, 2, 5, 6, 10])).tolist() == ["x"] * 4
    with pytest.raises(ValueError, match="source positions"):
        source_ids(meta, np.array([0, 2, 6, 7, 10]))
