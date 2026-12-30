import copy

import numpy as np
import pytest
import torch

from climb.adapt_data import math_loss, pack_sft
from climb.flat_fit import FlatFit, flatten, forward
from climb.projections import enable_packing
from climb.runtime import experiment_config
from model import Model


def test_exact_labels_and_positions():
    rng = np.random.default_rng(2)
    for n in (1, 3, 17, 103):
        lengths = rng.integers(2, 98, size=n)
        examples = [(rng.integers(0, 128, size=k), int(rng.integers(1, k))) for k in lengths]
        (_, _, _, gold), exact = pack_sft(examples, "cpu")
        for padding in (0, 1, 97, 195, 411):
            data, cu, size, labels = flatten(examples, exact + padding, n + 5, 97)
            assert size == exact and labels == len(gold)
            assert cu.dtype == np.int32
            assert cu[0] == 0 and cu[n] == size and cu[-1] == size + padding
            assert np.all((0 <= np.diff(cu)) & (np.diff(cu) <= 97))
            assert np.all(data[1, exact:] == -100)
            np.testing.assert_array_equal(data[1, data[1] != -100], gold.numpy())
            for i, (seq, start) in enumerate(examples):
                x, y, pos = data[:, cu[i] : cu[i + 1]]
                np.testing.assert_array_equal(x, seq[:-1])
                np.testing.assert_array_equal(y[start - 1 :], seq[start:])
                assert np.all(y[: start - 1] == -100)
                np.testing.assert_array_equal(pos, np.arange(len(seq) - 1))


@pytest.mark.parametrize("params", [(0, 6, 2), (3, 6, 2), (2, 1, 2), (1, 5, 1)])
def test_no_truncation(params):
    start, positions, segments = params
    with pytest.raises(ValueError):
        flatten([(np.array([1, 2, 3]), start)], positions, segments, 4)


def test_reject_if_one_example_might_need_windowing():
    cfg = experiment_config(
        vocab_size=128, d_model=32, d_ff=64, n_heads=4, n_kv_heads=2, n_layers=2, sliding_window=128
    )
    with pytest.raises(ValueError, match="sliding"):
        FlatFit(Model(cfg), 1024, 8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA attention and CE")
@pytest.mark.parametrize("blocks", [0, 2])
def test_packed_forward_and_backward_match_separate_answers(blocks):
    torch.manual_seed(92)
    rng = np.random.default_rng(22)
    cfg = experiment_config(
        vocab_size=128, d_model=512, d_ff=512, n_heads=8, n_kv_heads=2, n_layers=3, attn_res_blocks=blocks
    )
    ref = Model(cfg).cuda()
    trial = enable_packing(copy.deepcopy(ref))
    examples = [(rng.integers(0, 128, size=n), s) for n, s in [(101, 74), (29, 9), (129, 88), (6, 1)]]
    data, cu, size, labels = flatten(examples, 512, 12, 128)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        reference, metrics, n, count = math_loss(ref, examples, loss_kernel=True)
        loss, acc = forward(trial, torch.tensor(data, device="cuda"), torch.tensor(cu, device="cuda"), 128)
    assert size == n and labels == count
    assert abs(reference.item() - loss.item()) < 0.01
    assert abs(acc.item() - metrics["train/token_accuracy"].item()) <= 4 / labels
    reference.backward()
    loss.backward()
    expected, actual = [
        torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None]) for m in (ref, trial)
    ]
    assert (actual - expected).norm() / expected.norm() < 0.04


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA attention and CE")
def test_other_inputs_including_padding_cannot_reach_a_target():
    torch.manual_seed(234)
    cfg = experiment_config(vocab_size=128, d_model=512, d_ff=512, n_heads=8, n_kv_heads=2, n_layers=2)
    model = Model(cfg).cuda()
    question = np.arange(1, 64)
    data, cu, *_ = flatten([(question, 44), (question, 22)], 512, 9, 128)
    data[1, : cu[1]] = -100

    def score():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return forward(model, torch.tensor(data, device="cuda"), torch.tensor(cu, device="cuda"), 128)[
                0
            ]

    target = score()
    data[0, : cu[1]] = 3
    data[0, cu[2] :] = 75
    assert score().item() == target.item()
