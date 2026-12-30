import pytest

from climb.report import loop_timing


def test_loop_clock_counts_evaluation_and_save_once_each():
    # The second clock already includes the first two seconds of evaluation.
    rows = [
        {"time/segment_s": 5, "eval/seconds": 2},
        {"time/segment_s": 11, "time/checkpoint_s": 7, "eval/seconds": 3},
        {"time/segment_s": 6, "time/checkpoint_s": 2},
        {"time/segment_s": 10},
    ]
    assert loop_timing(rows, {2}) == [7, 21, 29, 31]
    with pytest.raises(ValueError, match="restart"):
        loop_timing(rows, set())


def test_short_segment_can_restart_with_longer_first_update():
    rows = [{"time/segment_s": 2, "time/checkpoint_s": 1}, {"time/segment_s": 50}]
    assert loop_timing(rows, {1}) == [3, 53]



def test_only_observed_steps_are_compared_in_event_histories():
    from climb.verify import check_history

    rows = [{"progress/step": i} for i in (1, 2, 3)]
    rows[1]["time/checkpoint_s"] = 17.0
    keys = ["progress/step", "time/checkpoint_s"]
    nulls = [{"time/checkpoint_s": None, **row} for row in rows]
    assert check_history(nulls, rows, keys) == 1
    assert check_history(rows, rows, keys) == 1
    assert check_history(rows[1:2], rows, keys) == 1
    with pytest.raises(ValueError, match="partial"):
        check_history(nulls, [dict(row, loss=0.1) for row in rows], keys + ["loss"])
    with pytest.raises(ValueError, match="expected 1"):
        check_history(rows[:1], rows, keys)
    with pytest.raises(ValueError, match="mismatch at 2"):
        check_history([{"progress/step": 2, "time/checkpoint_s": 15.0}], rows, keys)
    with pytest.raises(ValueError, match="mismatch at 2"):
        check_history([{"progress/step": 3, "time/checkpoint_s": 17.0}], rows, keys)
