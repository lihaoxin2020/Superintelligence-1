import numpy as np
import pytest

from climb.seed_pairs import mean_blocks, paired_decisions


def test_all_shared_questions_flip_in_opposite_directions():
    rng = np.random.default_rng(15)
    a = np.array([[0, 1, 1], [1, 0, 0]])
    out, samples = paired_decisions(a, 1 - a, rng, 1000)
    assert out["opposite"] == out["n"] == 3
    assert out["delta"] == out["low"] == out["high"] == 0
    assert (samples == 0).all()
    assert out["gain_both"] == out["loss_both"] == 0


def test_each_possible_pair_of_outcomes():
    a = np.array([[0, 0, 0, 1, 1, 1, 0, 0, 0], [0, 1, 0, 0, 1, 0, 0, 1, 0]])
    b = np.array([[1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 0, 0, 1, 0, 0, 1, 0, 0]])
    result, _ = paired_decisions(a, b, np.random.default_rng(7), 5000)
    assert result["gain_both"] == result["loss_both"] == result["neither"] == 1
    assert result["opposite"] == 2 and result["one_flip"] == 4
    assert result["delta"] == result["first_seed"] == result["second_seed"] == 0
    assert result["low"] < 0 < result["high"]
    b[0, 0] = 2
    with pytest.raises(ValueError, match="binary"):
        paired_decisions(a, b, np.random.default_rng(2), 100)
    with pytest.raises(ValueError, match="dimensions"):
        paired_decisions(a, b[:1], np.random.default_rng(2), 100)


def test_mean_text_keeps_one_denominator_per_block():
    result = mean_blocks(([[25.0, 10], [13.0, 4]], [[27.0, 10], [11.0, 4]]))
    assert np.array_equal(result, [[26.0, 10], [12.0, 4]])
    with pytest.raises(ValueError, match="label"):
        mean_blocks(([[25, 10]], [[27, 9]]))
