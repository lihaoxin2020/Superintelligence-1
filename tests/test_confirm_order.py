import pytest

from climb.choices import HEADLINE, SCIENCE
from climb.confirm_order import EFFECTS, check_counts, choices, shared


def test_execution_path_and_permutation_are_checked_before_matching():
    source = {"sha256": "stream", "order": {"sha256": "fingerprint"}}
    info = dict(data_hash="stream", attn_res_blocks=0, parameters=72903699, seed=1)
    routed = dict(info, attn_res_blocks=5, parameters=72945683, route_kernel=True, pack_projections=True)
    expected = shared(0, info, {"attn_res_blocks": 0}, source)
    cfg = {"attn_res_blocks": 5}
    reordered = dict(routed, row_order=source["order"])
    assert shared(3, reordered, cfg, source) == shared(2, routed, cfg, source) == expected
    with pytest.raises(ValueError, match="order"):
        shared(3, routed, cfg, source)
    with pytest.raises(ValueError, match="execution path"):
        shared(3, dict(reordered, route_kernel=False), cfg, source)
    assert shared(3, dict(reordered, seed=2), cfg, source) != expected


def test_count_check_detects_even_budget_preserving_mistakes():
    a = [4] * 6
    b = [4, 5, 3, 6, 2, 4]
    assert check_counts([a, b, a, b], [2, 4], 2, 24).tolist() == [False, True, True, True, True, False]
    c = [4, 4, 3, 7, 2, 4]
    with pytest.raises(ValueError, match="architectures"):
        check_counts([a, b, a, c], [2, 4], 2, 24)
    with pytest.raises(ValueError, match="within a square"):
        check_counts([a, c, a, c], [2, 4], 2, 24)
    d = [5, 5, 3, 6, 2, 3]
    with pytest.raises(ValueError, match="outside"):
        check_counts([a, d, a, d], [2, 4], 2, 24)
    with pytest.raises(ValueError, match="invalid square"):
        check_counts([a, b, a, b], [2, 3], 2, 24)


def test_interaction_is_the_second_change_minus_the_first():
    cells = [{t: [{"id": 0, "gold": 0, HEADLINE[t]: value}] for t in SCIENCE} for value in (0, 1, 1, 0)]
    result = choices(cells, reps=50, effects=EFFECTS)
    assert result["ordinary_order"]["science"]["delta"] == 1
    assert result["five_block_order"]["science"]["delta"] == -1
    assert result["interaction"]["science"] == {"delta": -2, "low": -2, "high": -2}
