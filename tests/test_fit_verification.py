import pytest

from climb.adapt_data import Question
from climb.fit import order_digest
from climb.verify_fit import counts, verify_batches


def test_eligible_positions_for_different_methods():
    first = ([9, 8, 7, 6, 5], 2)
    second = ([4, 3, 2, 1], 3)
    assert counts("math", [first, second]) == (7, 4)
    assert counts("preference", [[first, second]]) == (7, 4)
    assert counts("rejection", [[first, second]]) == (4, 3)
    assert counts("science", [Question([first, second], 0, [8, 8])]) == (7, 5)


def test_replay_detects_supervised_label_mismatch():
    class Mini:
        lengths = [5, 4]

        def __len__(self):
            return 2

        def __getitem__(self, i):
            return list(range(self.lengths[i])), 2

    cfg = dict(method="math", steps=1, epochs=1, batch_tokens=10, seed=23, lr=0.0002)
    row = {
        "train/batch_examples": 2,
        "progress/step": 1,
        "progress/epoch": 1,
        "progress/tokens": 7,
        "progress/labels": 5,
        "optim/lr": cfg["lr"],
        "train/loss": 1,
        "optim/grad_norm": 0.8,
        "speed/step_s": 0.1,
        "speed/tokens_per_s": 70,
    }
    assert verify_batches(cfg, [row], {"a": Mini()}, {"a": 1}) == (7, 5, 2)
    cfg["order_sha256"] = order_digest([(0, [("a", 0), ("a", 1)])])
    assert verify_batches(cfg, [row], {"a": Mini()}, {"a": 1}) == (7, 5, 2)
    with pytest.raises(ValueError, match="ordered examples"):
        verify_batches(dict(cfg, order_sha256="bad"), [row], {"a": Mini()}, {"a": 1})
    row["progress/labels"] = 4
    with pytest.raises(ValueError, match="labels"):
        verify_batches(cfg, [row], {"a": Mini()}, {"a": 1})


def test_retention_targets_are_separate_from_supervised_labels():
    class Mini:
        lengths = [3]

        def __len__(self):
            return 1

        def __getitem__(self, i):
            return [1, 2, 3], 1

    cfg = dict(
        method="math",
        steps=1,
        epochs=1,
        batch_tokens=10,
        seed=1,
        lr=0.00001,
        retain_kl=2.0,
        replay=dict(positions=2048, targets=256),
    )
    row = {
        "train/batch_examples": 1,
        "progress/step": 1,
        "progress/epoch": 1,
        "progress/tokens": 2,
        "progress/labels": 2,
        "progress/replay_positions": 2048,
        "progress/replay_targets": 256,
        "optim/lr": cfg["lr"],
        "train/task_loss": 0.7,
        "train/replay_kl": 0.15,
        "train/loss": 1.0,
        "optim/grad_norm": 0.8,
        "speed/step_s": 0.1,
        "speed/tokens_per_s": 20,
    }
    assert verify_batches(cfg, [row], {"a": Mini()}, {"a": 1}) == (2, 2, 1)
    for field, value, error in [
        ("progress/replay_positions", 0, "positions"),
        ("progress/replay_targets", 128, "targets"),
        ("train/replay_kl", -1, "KL"),
        ("train/loss", 0.7, "joint"),
    ]:
        with pytest.raises(ValueError, match=error):
            verify_batches(cfg, [{**row, field: value}], {"a": Mini()}, {"a": 1})


def test_profile_retains_full_schedule():
    from climb.fit import learning_rate

    class Single:
        lengths = [4]

        def __len__(self):
            return 1

        def __getitem__(self, i):
            return [1, 2, 3, 4], 2

    cfg = dict(method="math", steps=100, profile_steps=1, epochs=100, batch_tokens=4, seed=89, lr=0.0002)
    row = {
        "train/batch_examples": 1,
        "progress/step": 1,
        "progress/epoch": 1,
        "progress/tokens": 3,
        "progress/labels": 2,
        "optim/lr": learning_rate(1, 100, cfg["lr"]),
        "train/loss": 0.2,
        "optim/grad_norm": 0.4,
        "speed/step_s": 0.25,
        "speed/tokens_per_s": 12,
    }
    data = {"source": Single()}
    reps = {"source": 1}
    assert verify_batches(cfg, [row], data, reps) == (3, 2, 1)
    with pytest.raises(ValueError, match="LR"):
        verify_batches(cfg, [{**row, "optim/lr": cfg["lr"]}], data, reps)
    del cfg["profile_steps"]
    with pytest.raises(ValueError, match="update count"):
        verify_batches(cfg, [row], data, reps)


def test_order_digest_includes_group_boundaries_and_passes():
    a, b = ("x", 1), ("y", 1)
    schedules = [[(0, [a, b])], [(0, [b, a])], [(0, [a]), (0, [b])], [(1, [a, b])], [(0, [a, ("y", 0)])]]
    assert len({order_digest(s) for s in schedules}) == len(schedules)
