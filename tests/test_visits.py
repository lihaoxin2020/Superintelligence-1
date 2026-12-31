import pytest

from climb.policy_data import archive
from climb.visits import compare, responses, signal


def test_visits_track_which_questions_contribute_even_after_reordering():
    rows = [(1, 2), (2, 1), (3, 0), (3, 0), (2, 1), (1, 1)]
    ids, result = signal(rows, 2, 2, 3)
    assert ids == {1, 2, 3}
    assert result == dict(
        questions=3,
        visits=6,
        ever_rewarded=2,
        ever_mixed=2,
        repeatedly_mixed=1,
        mixed_visits=3,
        contributing_attempts=6,
        share_contributing=0.5,
    )
    with pytest.raises(ValueError, match="multiplicity"):
        signal(rows[:-1], 2, 2, 3)
    with pytest.raises(ValueError, match="reward"):
        signal([(1, 3)], 2, 1, 1)


def test_regrade_requires_stop():
    class Tokenizer:
        def decode(self, ids, skip_special_tokens):
            return r"<think>x</think> \boxed{" + str(ids[0]) + "}"

    prompts = [([6, 7], "2", "gsm", 1), ([2, 1], "7", "other", 0)]
    outputs = archive([[2, 32007], [2, 3], [7, 32000], [7, 32007]], 2)
    log = {"rollout/mixed": 1, "rollout/rewarded": 3}
    assert list(responses([prompts], [outputs], Tokenizer(), 2, [log])) == [
        (("gsm", 1, (6, 7), "2"), 1),
        (("other", 0, (2, 1), "7"), 2),
    ]
    log["rollout/rewarded"] += 1
    with pytest.raises(ValueError, match="reward mismatch"):
        list(responses([prompts], [outputs], Tokenizer(), 2, [log]))


def test_identical_questions_and_nested_control():
    small = ({1, 2}, {"base": "a"})
    large = ({1, 2, 3}, {"base": "a"})
    assert len(compare([small, small, small, large])) == 4
    with pytest.raises(ValueError, match="matched"):
        compare([small, small, large, large])
    with pytest.raises(ValueError, match="weights"):
        compare([small, small, small, (large[0], {"base": "b"})])
