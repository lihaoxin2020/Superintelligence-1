"""Experimental single-token Triton reduction for the upstream BlockAttnRes.

Only the training forward and backward are specialized. State dicts, parameter
identities, attention across tokens and the evaluation path remain upstream.
"""

import torch
from torch import nn
import triton
import triton.language as tl

from model import BlockAttnRes


@triton.jit
def _cast(x, BF: tl.constexpr):
    if BF:
        return x.to(tl.bfloat16).to(tl.float32)
    return x


@triton.jit
def _distribution(xs, offset, q, w, eps: tl.constexpr, M: tl.constexpr, D: tl.constexpr, BF: tl.constexpr):
    # The upstream implementation promotes the residual stack to FP32, then
    # uses BF16 contractions under autocast. Keep each token's vectors in registers.
    # Inductor passes ordinary Python float arguments as fp64. Keep the learned
    # normalization and its derivatives in FP32, as in the unfused operation.
    eps32 = tl.full((), eps, tl.float32)
    values = ()
    normalized = ()
    inverse = ()
    keys = ()
    scores = ()
    for i in tl.static_range(0, M):
        x = tl.load(xs[i] + offset).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / D) + eps32)
        z = x * inv
        key = _cast(z * w, BF)
        score = _cast(tl.sum(key * q, axis=0), BF)
        values += (_cast(x, BF),)
        normalized += (z,)
        inverse += (inv,)
        keys += (key,)
        scores += (score,)
    top = scores[0]
    for i in tl.static_range(1, M):
        top = tl.maximum(top, scores[i])
    unnormalized = ()
    denominator = 0.0
    for i in tl.static_range(0, M):
        raw = tl.exp(scores[i] - top)
        denominator += raw
        unnormalized += (raw,)
    weights = ()
    for i in tl.static_range(0, M):
        weights += (unnormalized[i] / denominator,)
    return values, normalized, inverse, keys, weights


@triton.jit
def _forward(
    X0, X1, X2, X3, X4, X5, Q, W, Y, eps: tl.constexpr, M: tl.constexpr, D: tl.constexpr, BF: tl.constexpr
):
    col = tl.arange(0, D)
    offset = tl.program_id(0) * D + col
    q = _cast(tl.load(Q + col).to(tl.float32), BF)
    w = tl.load(W + col).to(tl.float32)
    xs = (X0, X1, X2, X3, X4, X5)
    values, _, _, _, weights = _distribution(xs, offset, q, w, eps, M, D, BF)
    out = tl.full((D,), 0.0, tl.float32)
    for i in tl.static_range(0, M):
        out += _cast(weights[i], BF) * values[i]
    tl.store(Y + offset, _cast(out, BF))


@triton.jit
def _backward(
    X0,
    X1,
    X2,
    X3,
    X4,
    X5,
    Q,
    W,
    DY,
    G0,
    G1,
    G2,
    G3,
    G4,
    G5,
    DQ,
    DW,
    eps: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    BF: tl.constexpr,
):
    col = tl.arange(0, D)
    offset = tl.program_id(0) * D + col
    q = _cast(tl.load(Q + col).to(tl.float32), BF)
    w = tl.load(W + col).to(tl.float32)
    xs = (X0, X1, X2, X3, X4, X5)
    gs = (G0, G1, G2, G3, G4, G5)
    values, z, inv, keys, weights = _distribution(xs, offset, q, w, eps, M, D, BF)
    dy = _cast(tl.load(DY + offset).to(tl.float32), BF)
    da = ()
    dot = 0.0
    for i in tl.static_range(0, M):
        a = _cast(tl.sum(dy * values[i], axis=0), BF)
        da += (a,)
        dot += weights[i] * a
    dq = tl.full((D,), 0.0, tl.float32)
    dw = tl.full((D,), 0.0, tl.float32)
    for i in tl.static_range(0, M):
        # Softmax VJP followed by the RMSNorm VJP. The first term in dx
        # comes from the unnormalized value, the second from its key.
        ds = _cast(weights[i] * (da[i] - dot), BF)
        dk = _cast(q * ds, BF)
        dz = w * dk
        projection = tl.sum(z[i] * dz, axis=0) * (1.0 / D)
        dx = _cast(_cast(weights[i], BF) * dy, BF) + inv[i] * (dz - z[i] * projection)
        tl.store(gs[i] + offset, dx)
        dq += ds * keys[i]
        dw += dk * z[i]
    # Reduce the shared parameter gradients across tokens in PyTorch.
    tl.store(DQ + offset, dq)
    tl.store(DW + offset, dw)


class Route(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, weight, eps, bf, *xs):
        n = len(xs)
        dim = query.numel()
        if not 2 <= n <= 6 or not (dim > 0 and dim & (dim - 1) == 0):
            raise ValueError("unsupported routing shape")
        if (
            not query.is_contiguous()
            or not weight.is_contiguous()
            or query.shape != weight.shape
            or query.ndim != 1
            or any(t.shape != xs[0].shape or not t.is_contiguous() or t.shape[-1] != dim for t in xs)
        ):
            raise ValueError("routing expects matching contiguous tensors")
        if (
            any(t.device != query.device for t in (*xs, weight))
            or any(t.dtype not in (torch.float32, torch.bfloat16) for t in xs)
            or query.dtype != torch.float32
            or weight.dtype != torch.float32
            or xs[0].dtype != torch.float32
        ):
            raise ValueError("unsupported routing dtype or device")
        ctx.save_for_backward(query, weight, *xs)
        ctx.eps = eps
        ctx.bf = bf
        y = torch.empty_like(xs[0])
        padded = xs + (None,) * (6 - n)
        _forward[(y.numel() // dim,)](*padded, query, weight, y, eps, n, dim, bf, num_warps=4)
        return y

    @staticmethod
    def backward(ctx, grad):
        query, weight, *xs = ctx.saved_tensors
        n = len(xs)
        dim = query.numel()
        dy = grad.contiguous()
        dq = torch.empty_like(xs[0])
        dw = torch.empty_like(xs[0])
        gs = [torch.empty_like(t) for t in xs]
        padded = xs + [None] * (6 - n)
        padded_grad = gs + [None] * (6 - n)
        _backward[(dy.numel() // dim,)](
            *padded, query, weight, dy, *padded_grad, dq, dw, ctx.eps, n, dim, ctx.bf, num_warps=4
        )
        gq = dq.view(-1, dim).sum(0)
        if ctx.bf:
            gq = gq.bfloat16().float()
        return (gq, dw.view(-1, dim).sum(0), None, None, *gs)


class TrainingRoute(BlockAttnRes):
    def __init__(self, layer):
        nn.Module.__init__(self)
        self.key_norm = layer.key_norm
        self.query = layer.query
        self.train(layer.training)

    def forward(self, blocks, partial):
        sources = blocks if partial is None else blocks + [partial]
        if not self.training or not sources[0].is_cuda or len(sources) < 2:
            return super().forward(blocks, partial)
        bf = torch.is_autocast_enabled("cuda")
        if bf and torch.get_autocast_dtype("cuda") != torch.bfloat16:
            raise ValueError("routing kernel requires BF16 or FP32")
        return Route.apply(self.query, self.key_norm.weight, self.key_norm.eps, bf, *sources)


def enable(model):
    if not 1 <= model.attn_res_blocks <= 5 or model.cfg.d_model != 512:
        raise ValueError("expected a 512-wide residual attention model with at most five blocks")
    layers = [(name, m) for name, m in model.named_modules() if type(m) is BlockAttnRes]
    if not layers:
        raise ValueError("no upstream routing layers")
    before = {k: id(v) for k, v in model.named_parameters()}
    for name, layer in layers:
        model.set_submodule(name, TrainingRoute(layer))
    if before != {k: id(v) for k, v in model.named_parameters()}:
        raise RuntimeError("parameter identity changed")
    return model
