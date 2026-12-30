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
def test_captured_optimizer_matches_eager():
    torch.manual_seed(11)
    cfg = experiment_config(vocab_size=128, d_model=64, d_ff=96, n_heads=4, n_kv_heads=2, n_layers=2)
    if os.getenv("SI_VERIFY_FULL") == "1":
        cfg = experiment_config()
    eager = Model(cfg).cuda()
    graphed = copy.deepcopy(eager)
    a = build_optimizers(eager, cfg)
    b = build_optimizers(graphed, cfg)
    update = OptimizerStep(b, capture=True)
    for rate in (0.2, 0.7, 1.0, 1.0, 1.0, 0.85, 0.25):
        _set_lr(a, rate)
        _set_lr(b, rate)
        for p, q in zip(eager.parameters(), graphed.parameters()):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        for opt in a:
            opt.step()
        update()
        for p, q in zip(eager.parameters(), graphed.parameters()):
            assert torch.equal(p, q)
            for aa, bb in zip(a, b):
                for key, val in aa.state.get(p, {}).items():
                    assert torch.equal(val, bb.state[q][key])
    assert update.graph is not None
