import copy

import numpy as np
import pytest
import torch

from climb.kl_graph import ReplayBackward, masks
from climb.replay import ROWS, TARGETS, WIDTH, parent_kl
from climb.runtime import EOS, experiment_config
from model import Model


def models(device, blocks):
    torch.manual_seed(711)
    cfg = experiment_config(
        d_model=64, n_heads=2, n_kv_heads=1, d_ff=96, n_layers=3, attn_res_blocks=blocks
    )
    m = Model(cfg).to(device).train()
    frozen = copy.deepcopy(m).eval().requires_grad_(False)
    with torch.no_grad():
        m.tok_emb.weight.add_(torch.randn_like(m.tok_emb.weight) * 0.002)
    return m, frozen


@pytest.mark.parametrize("blocks", [0, 2])
@pytest.mark.parametrize("sep", [False, True])
def test_matching_document_attention(blocks, sep):
    m, frozen = models("cpu", blocks)
    ids = torch.tensor([[5, 2, EOS if sep else 11, 3, 4, 6, 4, EOS], [1, 2, 3, 4, 5, 6, 7, 8]])
    cols = torch.tensor([4, 6, 5])
    row = torch.tensor([0, 0, 1])
    batch = ids, row, cols
    before = parent_kl(m, frozen, batch)
    before.backward()
    grads = [p.grad.clone() for p in m.parameters()]
    m.zero_grad()
    after = parent_kl(m, frozen, batch, block_masks=masks(ids, sep))
    after.backward()
    torch.testing.assert_close(after, before)
    for p, g in zip(m.parameters(), grads, strict=True):
        torch.testing.assert_close(p.grad, g)


def sample(rng, sep):
    ids = rng.integers(0, 2048, size=(ROWS, WIDTH))
    if sep:
        ids[:, rng.choice(WIDTH - 1, 3)] = EOS
    loc = rng.choice(np.flatnonzero(ids != EOS), size=TARGETS, replace=False)
    r, c = np.divmod(np.sort(loc), WIDTH)
    return ids, r, c


@pytest.fixture
def deterministic_backward():
    # Repeating even the eager fused attention backward can change individual BF16
    # gradients. Isolate graph correctness without loosening the numerical check.
    state = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        torch.set_deterministic_debug_mode(state)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for graph capture")
@pytest.mark.parametrize("blocks", [0, 2])
def test_replays_after_changing_inputs_weights_and_existing_gradients(blocks, deterministic_backward):
    with torch.cuda.stream(torch.cuda.Stream()):
        compare_with_task_backward(blocks)


def compare_with_task_backward(blocks):
    m, parent = models("cuda", blocks)
    candidate = copy.deepcopy(m)
    step = ReplayBackward(candidate, parent, 0.5)
    rng = np.random.default_rng(719)
    with pytest.raises(ValueError, match="complete supervised"):
        step(sample(rng, False))
    with pytest.raises(ValueError, match="aliased"):
        shared = torch.zeros((), device="cuda")
        for p in candidate.parameters():
            p.grad = shared if p.ndim == 0 else torch.zeros_like(p)
        step(sample(rng, True))
    results = []
    for i in range(10):
        batch = sample(rng, i % 2)
        with torch.no_grad():
            for a, b in zip(m.parameters(), candidate.parameters(), strict=True):
                a.add_(torch.randn_like(a) * 0.0005)
                b.copy_(a)
        for model in (m, candidate):
            model.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                short = torch.as_tensor(batch[0][:2, :16], device="cuda")
                logits = model(short)
                task = torch.nn.functional.cross_entropy(logits[:, -1].float(), short[:, 0]) * 0.1
            del logits
            task.backward()
            del task
        with torch.autocast("cuda", dtype=torch.bfloat16):
            expected = parent_kl(m, parent, batch)
        (0.5 * expected).backward()
        measured = step(batch)
        assert step.replayed == (i >= 4)
        results.append((measured, expected.detach()))
        for a, b in zip(m.parameters(), candidate.parameters(), strict=True):
            torch.testing.assert_close(b.grad, a.grad, atol=5e-6, rtol=5e-4)
    assert set(step.graphs) == {False, True}
    assert all(p.grad is None for p in parent.parameters())
    assert not candidate.lm_head._forward_pre_hooks
    for a, b in results:
        torch.testing.assert_close(a, b, atol=2e-6, rtol=5e-5)
