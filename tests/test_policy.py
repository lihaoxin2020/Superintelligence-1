import copy

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from climb.policy import objective, refresh
from climb.policy_data import archive, grade
from climb.runtime import experiment_config
from climb.verify_policy import check_steps
from model import Model


def small():
    return Model(
        experiment_config(
            vocab_size=128,
            d_model=64,
            d_ff=128,
            n_heads=4,
            n_kv_heads=2,
            n_layers=2,
            sliding_window=4,
            max_seq_len=32,
        )
    )


def test_refresh_casts_without_replacing_captured_weights():
    m = small()
    s = copy.deepcopy(m).bfloat16()
    ids = [p.data_ptr() for p in s.parameters()]
    with torch.no_grad():
        m.tok_emb.weight.add_(0.1)
    refresh(s, m)
    assert [p.data_ptr() for p in s.parameters()] == ids
    assert torch.equal(m.tok_emb.weight.bfloat16(), s.tok_emb.weight)
    assert s.tok_emb.weight is s.lm_head.weight
    with pytest.raises(ValueError):
        refresh(s, s)


def test_matches_individual_completion_log_probs_and_gradients():
    m = small()
    ref = copy.deepcopy(m)
    data = [(([2, 3, 4, 5, 6], 2), 1.0), (([2, 3, 7, 8, 9, 10, 11], 2), -1.0)]
    total = objective(m, data, 256, fast=False)
    total.backward()
    expected = []
    for (seq, pos), a in data:
        values = torch.tensor(seq)
        logits = ref(values[None, :-1])[0, pos - 1 :]
        expected.append(F.cross_entropy(logits, values[pos:], reduction="sum") * a / 256)
    baseline = sum(expected)
    baseline.backward()
    torch.testing.assert_close(total, baseline, atol=5e-8, rtol=1e-5)
    for x, y in zip(m.parameters(), ref.parameters(), strict=True):
        if x.grad is not None:
            torch.testing.assert_close(x.grad, y.grad, atol=8e-7, rtol=3e-4)


def test_regrade_archive_with_exact_cursors():
    class Tok:
        def decode(self, ids, skip_special_tokens=False):
            return r"<think>x</think>\boxed{" + str(ids[0]) + "}"

    tok = Tok()
    task = [([22, 14], "7", "gsm", 2)]
    samples = [[7, 32000], [6, 32007]]
    matrix = archive(samples, 4)[None]
    pairs, stats = grade(task, samples, tok, 2, 4)
    assert len(pairs) == 2
    cfg = dict(draws=2, width=1, steps=1, limit=4, lr=1e-6, batch_tokens=128)
    initial = {
        "progress/step": 1,
        "progress/fraction": 1,
        "progress/groups": 1,
        "progress/generated": 4,
        "progress/updates": 1,
        "progress/tokens": 6,
        "progress/labels": 4,
        "optim/lr": 1e-6,
        "train/chunks": 1,
        "speed/step_s": 2.0,
        "speed/rollout_s": 1.0,
        "speed/learning_s": 0.5,
        "time/loop_s": 2.0,
        "speed/tokens_per_s": 3.0,
        "speed/generated_per_s": 4.0,
        "optim/grad_norm": 1.07,
        "train/loss": -0.1,
        **stats,
    }
    report = check_steps(cfg, [task], matrix, [initial], tok)
    assert report["updates"] == report["rewarded"] == 1 and report["labels"] == 4
    for key in ("progress/labels", "rollout/valid", "optim/lr", "speed/rollout_s", "speed/tokens_per_s"):
        with pytest.raises(ValueError):
            check_steps(cfg, [task], matrix, [{**initial, key: 0}], tok)
    matrix[0, 1, 0] = 7
    with pytest.raises(ValueError):
        check_steps(cfg, [task], matrix, [initial], tok)
    with pytest.raises(ValueError):
        check_steps(cfg, [task], np.empty((0, 0, 0)), [initial], tok)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA BF16 loss")
def test_fast_sequence_policy_gradient():
    m = small().cuda()
    trial = copy.deepcopy(m)
    pairs = [(([1, 2, 8, 9, 11, 19], 3), 1.0), (([1, 2, 8, 16, 7], 3), -1 / 3)]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        base = objective(m, pairs, 256, fast=False)
        fast = objective(trial, pairs, 256)
    base.backward()
    fast.backward()
    torch.testing.assert_close(base, fast, atol=1e-5, rtol=2e-3)
    for left, right in zip(m.parameters(), trial.parameters(), strict=True):
        if left.grad is not None:
            torch.testing.assert_close(left.grad, right.grad, atol=2e-4, rtol=0.02)


def test_speed_includes_every_draw_and_uses_elapsed_batch_time():
    from climb.policy_stats import summarize

    row = {
        "speed/rollout_s": 2,
        "speed/learning_s": 1,
        "rollout/batch": 16,
        "rollout/generated": 60,
        "rollout/slots": 128,
        "rollout/rewarded": 3,
        "rollout/valid": 11,
        "rollout/mixed": 1,
        "train/positions": 20,
        "train/response_tokens": 12,
        "speed/peak_allocated_gib": 5,
        "speed/peak_reserved_gib": 7,
        "time/loop_s": 3.5,
    }
    records = [row, {**row, "time/loop_s": 8, "rollout/generated": 120, "speed/rollout_s": 3}]
    assert summarize(records)["generated_per_s"] == 180 / 5
    assert summarize(records)["attempts_per_s"] == 32 / 8
    later = summarize(records, 1)
    assert later["generated_per_s"] == 40
    assert later["loop_s"] == 4.5
    assert later["useful_fraction"] == 120 / 128
    from climb.policy_stats import combine, repeat

    pair = combine([summarize(records[:1]), later])
    assert pair["useful_fraction"] == 180 / 256 and pair["slot_rate"] == 256 / 5
    assert pair["generated_per_s"] == 180 / 5 and pair["attempts_per_s"] == 32 / 8
    with pytest.raises(ValueError, match="generation slots"):
        summarize([{**row, "rollout/slots": 21}])
    with pytest.raises(ValueError, match="distinct"):
        repeat([({"seed": 17}, records, records), ({"seed": 17}, records, records)])
    with pytest.raises(ValueError, match="distinct"):
        repeat([({"seed": 17, "lr": 1}, records, records), ({"seed": 19, "lr": 2}, records, records)])
    with pytest.raises(ValueError):
        summarize(records, 2)
    with pytest.raises(ValueError):
        summarize([{**row, "time/loop_s": 2.1}])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA policy refresh")
@pytest.mark.parametrize("fp8", [False, True])
def test_rollout_graph_tracks_new_weights_and_draws(fp8):
    from climb.kv_kernel import TrialDecoder

    torch.manual_seed(7312)
    cfg = experiment_config(
        vocab_size=128,
        d_model=512,
        d_ff=512,
        n_heads=8,
        n_kv_heads=2,
        n_layers=2,
        sliding_window=8,
        max_seq_len=128,
    )
    trainable = Model(cfg).cuda()
    sampler = copy.deepcopy(trainable).eval().requires_grad_(False).bfloat16()
    prompts = [[4, 7, 13, 36], [5, 2, 7], [9, 2, 1, 1, 8], [22, 8]]
    a = TrialDecoder(sampler, 4, 64, fp8=fp8, graph=True, stops=())
    b = TrialDecoder(sampler, 4, 64, fp8=fp8, graph=False, stops=())
    original = a.generate(prompts, 13)
    assert original == b.generate(prompts, 13)
    trainable.load_state_dict(Model(cfg).state_dict())
    refresh(sampler, trainable)
    updated = a.generate(prompts, 13)
    assert updated != original and updated == b.generate(prompts, 13)
    stochastic = TrialDecoder(sampler, 4, 64, fp8=fp8, temperature=1, graph=True, stops=())
    repeated = [prompts[0]] * 4
    one = stochastic.generate(repeated, 19, include_stop=True)
    two = stochastic.generate(repeated, 19, include_stop=True)
    assert len(set(tuple(x) for x in one + two)) == 8
    assert stochastic.graph is not None
