import pytest

from climb.adapt_data import Question
from climb.verify_fit import counts, verify_batches


def test_eligible_positions_for_different_methods():
    first = ([9, 8, 7, 6, 5], 2)
    second = ([4, 3, 2, 1], 3)
    assert counts("math", [first, second]) == (7, 4)
    assert counts("preference", [[first, second]]) == (7, 4)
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
    row["progress/labels"] = 4
    with pytest.raises(ValueError, match="labels"):
        verify_batches(cfg, [row], {"a": Mini()}, {"a": 1})
