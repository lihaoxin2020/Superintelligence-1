import copy
import math

import numpy as np
import pytest
import torch

from climb.preferences import label_samples, preference_loss, preference_objective
from climb.runtime import experiment_config
from model import Model


class FakeTokenizer:
    output = {
        1: r"<think>3+5=8</think>\boxed{8}",
        2: r"<think>3+5=7</think>\boxed{7}",
        3: r"<think>3+5=9</think>\boxed{8}",
        4: r"\boxed{8}",
        5: r"<think>3+5=8</think>\boxed{7}\boxed{8}",
    }

    def decode(self, ids, skip_special_tokens):
        return self.output[ids[0]]


def test_draws_filtered_before_pairing():
    samples = [[i] * n for i, n in [(1, 31), (1, 15), (2, 16), (3, 16), (4, 16), (1, 32), (5, 15)]]
    retained, counts = label_samples(samples, "8", FakeTokenizer(), 32)
    assert retained == ([1] * 15 + [32007], [2] * 16 + [32007])
    assert counts == {"correct": 3, "wrong": 1, "contradiction": 1, "invalid": 3}
    assert label_samples(samples[:2], "8", FakeTokenizer(), 32)[0] is None


def test_preference_direction_and_teacher_offset():
    logits = torch.tensor([[-3.0, -2.0], [-5.0, -1.0]], requires_grad=True)
    baseline = logits.detach().clone()
    loss, stats = preference_objective(logits, baseline, 8, 0.1, 0.4)
    assert stats["train/preference_loss"] == pytest.approx(math.log(2))
    assert loss.item() == pytest.approx(math.log(2) + 0.4)
    loss.backward()
    assert (logits.grad[:, 0] < 0).all()
    assert (logits.grad[:, 1] > 0).all()
    changed = baseline + torch.tensor([[3.0, -2.0], [1.0, -2.0]])
    assert preference_objective(changed, baseline, 8, 0.1, 0)[0] < math.log(2)


def test_reference_has_no_gradient_and_prompt_is_masked():
    torch.manual_seed(8)
    cfg = experiment_config(vocab_size=64, d_model=32, n_heads=4, n_kv_heads=2, n_layers=2, d_ff=64)
    m = Model(cfg)
    ref = copy.deepcopy(m).eval()
    data = [
        [(np.array([2, 3, 4, 5, 6]), 3), (np.array([2, 3, 4, 20]), 3)],
        [(np.array([7, 9, 11, 12]), 2), (np.array([7, 9, 13, 14, 15]), 2)],
    ]
    loss, stats, positions, labels = preference_loss(m, data, ref, 0.1, 0.2)
    assert labels == 8 and positions == 14
    assert stats["train/margin"] == 0
    assert loss.isfinite()
    loss.backward()
    assert all(p.grad is None for p in ref.parameters())
    assert torch.isfinite(m.tok_emb.weight.grad).all()
    assert m.tok_emb.weight.grad.norm() > 0
    with pytest.raises(ValueError):
        preference_loss(m, data, m, 0.1, 0.2)
