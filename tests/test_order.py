import numpy as np
import pytest

from climb.order import EOS, bounds, multiset, one_phase, permute


def test_shuffling_preserves_documents_across_epochs_and_short_last():
    # Include a repeated document, a one-token phase tail, and the extra lookahead.
    src = np.array([1, 2, EOS, 5, EOS, 1, 2, EOS, EOS, 7, 8, 9, EOS, EOS], dtype="<u2")
    edges = bounds(src)
    assert list(edges) == [0, 3, 5, 8, 9, 13]
    assert multiset(src, edges) != multiset(src[3:], bounds(src[3:]))
    modified = src.copy()
    modified[:2] = [2, 1]
    assert multiset(src, edges) != multiset(modified, edges)
    with pytest.raises(ValueError):
        bounds(src[:-1])


def test_permutation_reproducible_and_order_changed(tmp_path):
    src = np.array([1, 2, EOS, 5, EOS, 1, 2, EOS, EOS, 7, 8, 9, EOS, EOS], dtype="<u2")
    out = tmp_path / "first.u16"
    again = tmp_path / "second.u16"
    sha, count = permute(src, out, 1337)
    assert count == 5 and sha == multiset(src, bounds(src))
    assert sha == permute(src, again, 1337)[0]
    assert out.read_bytes() == again.read_bytes() != src.tobytes()


def test_merged_schedule():
    combined = one_phase(
        [
            dict(realized={"a": 40, "b": 30}, documents={"a": 4, "b": 8}),
            dict(realized={"a": 15, "c": 15}, documents={"a": 1, "c": 2}),
        ]
    )
    assert combined["tokens"] == 100
    assert combined["documents"] == {"a": 5, "b": 8, "c": 2}
    assert combined["realized"] == combined["weights"] == {"a": 55, "b": 30, "c": 15}
