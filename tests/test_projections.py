import copy

import pytest
import torch

from climb.projections import enable_packing
from climb.runtime import experiment_config
from model import Model


def make_model(blocks):
    return Model(
        experiment_config(
            vocab_size=128,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            d_model=64,
            d_ff=96,
            max_seq_len=128,
            attn_res_blocks=blocks,
        )
    )


@pytest.mark.parametrize("blocks", [0, 2])
def test_grouped_projections_keep_parameters_and_gradients(blocks):
    torch.manual_seed(47)
    plain = make_model(blocks)
    packed = copy.deepcopy(plain)
    before = {k: id(p) for k, p in packed.named_parameters()}
    assert enable_packing(packed) is packed
    assert before == {k: id(p) for k, p in packed.named_parameters()}
    assert packed.state_dict().keys() == plain.state_dict().keys()
    tokens = torch.randint(128, (3, 31))
    plain.train()
    packed.train()
    a, b = plain(tokens), packed(tokens)
    torch.testing.assert_close(a, b, atol=2e-6, rtol=3e-5)
    dy = torch.randn_like(a)
    a.backward(dy)
    b.backward(dy)
    for (name, p), (other, q) in zip(plain.named_parameters(), packed.named_parameters(), strict=True):
        assert name == other and p.grad is not None and q.grad is not None
        torch.testing.assert_close(p.grad, q.grad, atol=5e-5, rtol=3e-5, msg=lambda s: name + " " + s)
    plain.eval()
    packed.eval()
    with torch.no_grad():
        torch.testing.assert_close(plain(tokens), packed(tokens), atol=0, rtol=0)


def test_reject_biased_projection_and_empty_models():
    model = make_model(0)
    first = next(m for m in model.modules() if hasattr(m, "q_proj"))
    first.q_proj.bias = torch.nn.Parameter(torch.zeros(64))
    with pytest.raises(ValueError, match="bias-free"):
        enable_packing(model)
    with pytest.raises(ValueError, match="no projections"):
        enable_packing(torch.nn.Identity())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="compiled mixed precision on CUDA")
def test_compiled_bf16_projections():
    torch.manual_seed(72)
    model = make_model(0).train().cuda()
    trial = enable_packing(copy.deepcopy(model))
    inputs = torch.randint(128, (4, 64), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        a = model(inputs)
        b = torch.compile(trial, fullgraph=True, dynamic=False)(inputs)
    dy = torch.randn_like(a)
    a.backward(dy)
    b.backward(dy)
    grad = [torch.cat([p.grad.flatten() for p in m.parameters()]) for m in (model, trial)]
    assert ((a - b).float().norm() / a.float().norm()).item() < 0.03
    assert ((grad[1] - grad[0]).norm() / grad[0].norm()).item() < 0.05


def test_training_and_replay_share_opt_in_paths():
    from climb.pretrain import training_execution
    from climb.route_kernel import TrainingRoute

    base = make_model(0)
    assert training_execution(base) is base
    assert not any(getattr(m, "pack_projections", False) for m in base.modules())
    with pytest.raises(ValueError, match="512-wide"):
        training_execution(base, route_kernel=True)
    model = Model(experiment_config(vocab_size=128, n_layers=2, attn_res_blocks=2)).eval()
    tokens = torch.arange(16).reshape(2, -1)
    with torch.no_grad():
        logits = model(tokens)
    params = {name: id(p) for name, p in model.named_parameters()}
    training_execution(model, pack_projections=True, route_kernel=True)
    assert isinstance(model.final_attn_res, TrainingRoute)
    assert all(m.attn.pack_projections and m.mlp.pack_projections for m in model.layers)
    assert params == {name: id(p) for name, p in model.named_parameters()}
    with torch.no_grad():
        torch.testing.assert_close(model(tokens), logits, atol=0, rtol=0)
