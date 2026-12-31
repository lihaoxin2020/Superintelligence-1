import numpy as np
import pytest

from climb.policy_data import PAD, archive, batches, grade, leave_one_out, reward, unpack


def test_leave_one_out_matches_manual_baseline():
    y = [[0, 1, 1, 0], [1, 1, 1, 1], [0, 0, 1, 0], [0, 0, 0, 0]]
    a = leave_one_out(y)
    np.testing.assert_allclose(a.sum(1), 0, atol=1e-12)
    for i, row in enumerate(y):
        for j, v in enumerate(row):
            assert a[i, j] == pytest.approx(v - np.mean(row[:j] + row[j + 1 :]))
    for bad in ([[1]], [2, 3], [[1, 2]], [[]], []):
        with pytest.raises(ValueError):
            leave_one_out(bad)


def test_graded_responses_keep_actual_stop_and_omit_constant_groups():
    class Tok:
        def decode(self, values, skip_special_tokens):
            return r"<think>x</think> \boxed{" + ("7" if 1 in values else "3") + "}"

    prompts = [([4, 5, 6], "7", "math", 0), ([8, 9], "3", "math", 1)]
    draws = [[1, 32007], [2, 32000], [1, 1, 1], [1, 32000], [2, 32007], [2, 32007], [2, 32007], [2, 32007]]
    a = archive(draws, 3)
    assert unpack(a) == draws
    items, stats = grade(prompts, draws, Tok(), 4, 3)
    assert stats["rollout/generated"] == 17 and stats["rollout/stopped"] == 7
    assert stats["rollout/mixed"] == 1 and stats["rollout/rewarded"] == 6
    assert stats["rollout/raw_correct"] == 7 and stats["rollout/valid"] == 7
    assert stats["train/response_tokens"] == 9 and stats["train/positions"] == 17
    assert [item[0][0][-1] for item in items] == [32007, 32000, 32000, 1]
    assert [item[1] for item in items] == pytest.approx([2 / 3, -2 / 3, 2 / 3, -2 / 3])
    assert [len(s) for s in batches(items, 8)] == [2, 1, 1]
    for wrong in [[32007, 1], [1], [1, 2, 4, 5], [99999]]:
        with pytest.raises(ValueError):
            grade(prompts, [wrong, *draws[1:]], Tok(), 4, 3)
    a[0, 0] = PAD
    with pytest.raises(ValueError, match="noncontiguous"):
        unpack(a)


def test_exact_number_and_format_are_separate():
    s = r"<think>x</think> \boxed{1,200}"
    assert reward(s, "1200", True) == (1, 1, 1)
    assert reward(s, "1200", False) == (0, 0, 1)
    assert reward(s, "24", True) == (0, 1, 0)
    assert reward(s + s, "1200", True) == (0, 0, 1)
    assert reward(r"\boxed{8}", "8", True) == (0, 0, 1)
    assert reward(r"<think>x</think>", "8", True) == (0, 0, 0)


def test_slot_count_includes_finished_rows_and_periodic_check():
    class Tok:
        def decode(self, values, skip_special_tokens):
            return ""

    prompts = [([1, 2], "5", "test", 0)]
    for longest, limit, expected in [
        (1, 320, 16),
        (16, 320, 16),
        (17, 320, 32),
        (25, 29, 29),
        (35, 35, 35),
    ]:
        seq = [3] * (longest - 1) + [32007]
        _, stats = grade(prompts, [seq, [32000]], Tok(), 2, limit)
        assert stats["rollout/generated"] == longest + 1
        assert stats["rollout/slots"] == expected * 2


def test_compaction_recounts_adaptive_rows_without_changing_the_loss_data():
    class Tok:
        def decode(self, values, skip_special_tokens):
            return r"<think>x</think> \boxed{" + str(values[0]) + "}"

    prompts = [([1, 2], "5", "test", 0), ([1, 3], "7", "test", 1)]
    counts = [17, 4, 32, 8, 2, 3, 33, 5]
    rows = [[id] * (n - 1) + [32007] for n, id in zip(counts, [5, 6, 5, 6, 7, 7, 7, 5], strict=True)]
    fixed, a = grade(prompts, rows, Tok(), 4, 64)
    adaptive, b = grade(prompts, rows, Tok(), 4, 64, minimum=2)
    assert a["rollout/slots"] == 8 * 48
    assert b["rollout/slots"] == (8 + 4 + 2) * 16
    assert a == {**b, "rollout/slots": 8 * 48} and adaptive == fixed
    with pytest.raises(ValueError):
        grade(prompts, rows, Tok(), 4, 47, minimum=2)
    with pytest.raises(ValueError):
        grade(prompts, rows, Tok(), 4, 64, minimum=3)


def test_repeated_passes_keep_whole_buckets_without_changing_the_first_draw():
    import random

    from climb.policy_data import passes

    items = [("a", "bb"), ("ccc", "dddd"), ("eeeee", "ffffff"), ("ggggggg", "hhhhhhhh")]
    before = items.copy()
    assert passes(items, 1, random.Random(8)) == items
    actual = passes(items, 4, random.Random(8))
    assert actual == passes(items, 4, random.Random(8))
    assert before == items == actual[:4]
    assert len(actual) == 16 and actual[4:8] != before
    for offset in range(0, 16, 4):
        assert sorted(actual[offset : offset + 4]) == sorted(items)
    for bad in (True, 0, -2, 2.5):
        with pytest.raises(ValueError, match="invalid passes"):
            passes(items, bad, random.Random(8))
