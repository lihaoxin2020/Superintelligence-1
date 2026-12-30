import copy
import os

import pytest
import torch

from climb.optim import OptimizerStep
from climb.pretrain import original_config
from climb.runtime import experiment_config
from model import Model
from train import _set_lr, build_optimizers


def test_resume_shape_only():
    old = {"micro": 8, "accumulation": 8, "recipe": "baseline"}
    changed = {**old, "micro": 16, "accumulation": 4}
    assert original_config(changed, old) == old
    for key, val in [("micro", 8), ("accumulation", 8), ("recipe", "quota")]:
        with pytest.raises(ValueError):
            original_config({**changed, key: val}, old)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph verification")
@pytest.mark.parametrize("dynamic", [False, True])
def test_captured_optimizer_matches_eager(dynamic):
    torch.manual_seed(11)
    cfg = experiment_config(vocab_size=128, d_model=64, d_ff=96, n_heads=4, n_kv_heads=2, n_layers=2)
    if os.getenv("SI_VERIFY_FULL") == "1":
        cfg = experiment_config()
    eager = Model(cfg).cuda()
    graphed = copy.deepcopy(eager)
    a = build_optimizers(eager, cfg)
    b = build_optimizers(graphed, cfg)
    update = OptimizerStep(b, capture=True, dynamic=dynamic)
    for i, rate in enumerate((0.2, 0.7, 0.93, 1.0, 1.0, 1.0, 0.85, 0.25)):
        _set_lr(a, rate)
        _set_lr(b, rate)
        for p, q in zip(eager.parameters(), graphed.parameters()):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        for opt in a:
            opt.step()
        update()
        assert update.replayed == (i >= 2 and (dynamic or rate == 1.0))
        for p, q in zip(eager.parameters(), graphed.parameters()):
            assert torch.equal(p, q)
            for aa, bb in zip(a, b):
                for key, val in aa.state.get(p, {}).items():
                    assert torch.equal(val, bb.state[q][key])
    assert update.graph is not None


@torch.no_grad()
def test_deferred_muon_uses_live_rate():
    torch.manual_seed(617)
    cfg = experiment_config(vocab_size=128, d_model=64, d_ff=96, n_heads=4, n_kv_heads=2, n_layers=2)
    eager = Model(cfg)
    deferred = copy.deepcopy(eager)
    a = build_optimizers(eager, cfg)
    b = build_optimizers(deferred, cfg)
    for rate in [0.7, 1.0, 0.5, 0.33, 0.1]:
        for p, q in zip(eager.parameters(), deferred.parameters(), strict=True):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        _set_lr(a, rate)
        _set_lr(b, 1.0)
        a[0].step()
        pending = []
        b[0].step(pending_updates=pending)
        assert len(pending) == len(b[0].param_groups[0]["params"])
        _set_lr(b, rate)
        for g, p, delta, mask in pending:
            p.addcmul_(p, mask, value=-g["lr"] * g["weight_decay"])
            p.add_(delta, alpha=-g["lr"])
        for p, q in zip(eager.parameters(), deferred.parameters(), strict=True):
            assert torch.equal(p, q)
