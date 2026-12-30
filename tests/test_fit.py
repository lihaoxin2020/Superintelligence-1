import numpy as np
import pytest
import torch

from climb.adapt_data import Question, math_loss, pack_sft, plan, ranking_objective
from climb.fit import learning_rate
from climb.instruction import split_openmath
from climb.runtime import experiment_config
from model import Model


def test_only_assistant_labels_are_predicted():
    examples = [(np.array([7, 8, 9, 11, 55]), 3), (np.array([5, 8, 7, 3, 4, 9, 1]), 4)]
    (ids, rows, cols, gold), n = pack_sft(examples, "cpu")
    assert n == 10 and ids.shape == (2, 6)
    assert rows.tolist() == [0, 0, 1, 1, 1] and cols.tolist() == [2, 3, 3, 4, 5]
    assert gold.tolist() == [11, 55, 4, 9, 1]
    cfg = experiment_config(vocab_size=64, d_model=32, n_heads=4, n_kv_heads=2, n_layers=2, d_ff=64)
    model = Model(cfg)
    loss, _, tokens, labels = math_loss(model, examples)
    assert tokens == 10 and labels == 5
    ref = torch.nn.functional.cross_entropy(model(ids)[rows, cols], gold)
    torch.testing.assert_close(loss, ref)
    loss.backward()
    assert torch.isfinite(model.tok_emb.weight.grad).all()


def test_ranking_ignores_padding_and_permutation():
    first = Question([([9, 2], 1), ([3, 1, 9], 2)], 0, [3, 5])
    second = Question([([2, 4], 1), ([4, 1], 1), ([7, 1], 1)], 1, [2, 2, 4])
    a = torch.tensor([-1.0, -4.0, -3.0, -2.0, -8.0], requires_grad=True)
    score, stats = ranking_objective(a, [first, second], 0.4)
    assert stats["train/acc"] == 1 and stats["train/acc_norm"] == 1
    reverse = Question(first.pairs[::-1], 1, first.chars[::-1])
    swapped, _ = ranking_objective(a[[1, 0, 2, 3, 4]], [reverse, second], 0.4)
    torch.testing.assert_close(score, swapped)
    score.backward()
    assert (a.grad[[0, 3]] < 0).all() and (a.grad[[1, 2, 4]] > 0).all()


def test_plan_is_deterministic_and_uses_all_rows():
    class Source:
        lengths = [3, 10, 8]
        widths = [1, 2, 3]

        def __len__(self):
            return len(self.lengths)

    sources = {"x": Source()}
    steps = plan(sources, {"x": 2}, 2, 24, 12)
    assert steps == plan(sources, {"x": 2}, 2, 24, 12)
    for epoch in range(2):
        ids = [i for ep, batch in steps if ep == epoch for _, i in batch]
        assert sorted(ids) == [0, 0, 1, 1, 2, 2]
    for _, b in steps:
        assert max(Source.lengths[i] for _, i in b) * sum(Source.widths[i] for _, i in b) <= 24
    with pytest.raises(ValueError):
        plan(sources, {"x": 2}, 2, 12, 12)
    assert learning_rate(4, 100, 0.01) == 0.01
    assert learning_rate(100, 100, 0.01) == pytest.approx(0.0005)


def test_openmath_does_not_train_mismatched_answer():
    row = dict(
        problem="What is ten minus one?",
        expected_answer="9",
        generated_solution="Subtract one from ten to reach the previous integer.\n\\[\\boxed{9}\\]",
    )
    clean = split_openmath(row)
    assert clean[2] == r"\boxed{9}" and not clean[1].endswith(r"\[")
    assert split_openmath({**row, "expected_answer": "8"}) is None
