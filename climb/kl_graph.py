"""Replay a frozen-parent KL backward pass after the ordinary supervised backward pass."""

from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from climb.replay import ROWS, TARGETS, WIDTH, parent_kl
from climb.runtime import EOS


class DocumentMask(NamedTuple):
    matrix: torch.Tensor

    def attend_documents(self, q, k, v):
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=self.matrix, enable_gqa=q.size(1) != k.size(1)
        )


def masks(ids, boundaries):
    """Select the same SDPA path as the uncaptured model, without a data-dependent device sync."""
    if not boundaries:
        return None, None
    positions = torch.arange(ids.shape[1], device=ids.device)
    causal = positions[None, :] <= positions[:, None]
    # EOS belongs to the document to its left. The next token starts a fresh one.
    docs = F.pad((ids[:, :-1] == EOS).cumsum(1), (1, 0))
    same = docs[:, :, None] == docs[:, None, :]
    mask = DocumentMask((causal & same).unsqueeze(1))
    # Every row fits in the local window, so both paths have the same mask.
    return mask, mask


class ReplayBackward:
    """Capture only the KL computation. Preserve any previously accumulated gradients."""

    def __init__(self, model, parent, weight):
        self.model = model
        self.parent = parent
        self.weight = weight
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.device = self.params[0].device
        if self.device.type != "cuda" or not np.isfinite(weight) or weight <= 0:
            raise ValueError("expected CUDA and a positive retention weight")
        if model is parent or parent.training or any(p.requires_grad for p in parent.parameters()):
            raise ValueError("a frozen, independent reference is required")
        for cfg in (model.cfg, parent.cfg):
            if cfg.dropout or getattr(cfg, "bigram", False) or 0 < cfg.sliding_window < WIDTH:
                raise ValueError("requires standard inputs, zero dropout and a full replay window")
        self.graphs = {}
        self.replayed = False
        self.warmup = {False: 0, True: 0}
        self.inputs = None
        self.accumulated = None

    def _run(self, boundaries):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            kl = parent_kl(
                self.model, self.parent, self.inputs, block_masks=masks(self.inputs[0], boundaries)
            )
        (self.weight * kl).backward()
        return kl.detach()

    def __call__(self, batch):
        ids, row, col = batch
        if ids.shape != (ROWS, WIDTH) or row.shape != (TARGETS,) or col.shape != (TARGETS,):
            raise ValueError("unexpected KL batch shape")
        boundaries = bool(np.any(ids[:, :-1] == EOS))
        values = [torch.as_tensor(v, dtype=torch.long, device=self.device) for v in batch]
        if self.inputs is None:
            self.inputs = values
        else:
            torch._foreach_copy_(self.inputs, values)
        grads = [p.grad for p in self.params]
        if any(g is None for g in grads):
            raise ValueError("KL must follow a complete supervised backward pass")
        if len({g.data_ptr() for g in grads}) != len(grads):
            raise ValueError("aliased task gradients")
        self.replayed = self.warmup[boundaries] >= 2
        if not self.replayed:
            self.warmup[boundaries] += 1
            return self._run(boundaries)
        # Real task gradients can move between updates, especially with set_to_none=True.
        # Both captures share these permanent buffers and execute serially.
        if self.accumulated is None:
            self.accumulated = [g.detach().clone() for g in grads]
        else:
            torch._foreach_copy_(self.accumulated, grads)
        if boundaries not in self.graphs:
            graph = torch.cuda.CUDAGraph()
            try:
                for p, scratch in zip(self.params, self.accumulated, strict=True):
                    p.grad = scratch
                stream = torch.cuda.current_stream(self.device)
                if stream == torch.cuda.default_stream(self.device):
                    stream = None
                with torch.cuda.graph(graph, stream=stream):
                    result = self._run(boundaries)
            finally:
                for p, grad in zip(self.params, grads, strict=True):
                    p.grad = grad
            self.graphs[boundaries] = graph, result
        graph, result = self.graphs[boundaries]
        graph.replay()
        torch._foreach_copy_(grads, self.accumulated)
        return result.clone()
