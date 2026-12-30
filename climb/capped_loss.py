"""Row-wise softcap and cross entropy, with no full-size FP32 vocabulary buffers.

The ordinary eager path rounds capped logits to BF16 and so does its backward
pass. In our compiled training graph Inductor fuses these casts away. The
rounding choice here is explicit. Only the raw logits and two FP32 numbers
per position are saved for the backward pass, together with the labels.
"""

import math
import os

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"


@triton.jit
def _tanh(x, INTERPRET: tl.constexpr):
    if INTERPRET:
        # The CPU interpreter cannot call CUDA libdevice.
        e = tl.exp(-2.0 * tl.abs(x))
        t = (1.0 - e) / (1.0 + e)
        return tl.where(x >= 0, t, -t)
    else:
        return libdevice.tanh(x)


@triton.jit
def _rounded(x, ROUND: tl.constexpr):
    if ROUND:
        return x.to(tl.bfloat16).to(tl.float32)
    else:
        return x


@triton.jit
def _forward(
    X,
    Y,
    L,
    P,
    M,
    S,
    CAP: tl.constexpr,
    V: tl.constexpr,
    TILE: tl.constexpr,
    ROUND: tl.constexpr,
    PREDICT: tl.constexpr,
    INTERPRET: tl.constexpr,
):
    i = tl.program_id(0)
    j = tl.arange(0, TILE)
    original = tl.load(Y + i)
    label = original.to(tl.int32)
    offset = i * V
    x = tl.load(X + offset + j, j < V, other=0.0).to(tl.float32)
    cap = tl.full((), CAP, tl.float32)
    inv = tl.full((), 1.0 / CAP, tl.float32)
    z = _rounded(cap * _tanh(x * inv, INTERPRET), ROUND)
    z = tl.where(j < V, z, -float("inf"))
    top = tl.max(z, axis=0)
    log_sum = tl.log(tl.sum(tl.exp(z - top), axis=0))
    # The reduction selects the target without a label-dependent pointer.
    target = tl.sum(tl.where(j == label, z, 0.0), axis=0)
    nll = (top - target) + log_sum
    valid = (original >= 0) & (original < V)
    loss = tl.where(valid, nll, tl.where(original == -100, 0.0, float("nan")))
    tl.store(L + i, loss)
    tl.store(M + i, top)
    tl.store(S + i, log_sum)
    if PREDICT:
        # Preserve PyTorch's first-index rule for ties after BF16 rounding.
        tl.store(P + i, tl.min(tl.where(z == top, j, TILE), axis=0))


@triton.jit
def _backward(
    X,
    Y,
    M,
    S,
    DL,
    DX,
    CAP: tl.constexpr,
    V: tl.constexpr,
    TILE: tl.constexpr,
    ROUND: tl.constexpr,
    INTERPRET: tl.constexpr,
):
    i = tl.program_id(0)
    j = tl.program_id(1) * TILE + tl.arange(0, TILE)
    original = tl.load(Y + i)
    label = original.to(tl.int32)
    offset = i * V + j
    x = tl.load(X + offset, j < V, other=0.0).to(tl.float32)
    cap = tl.full((), CAP, tl.float32)
    inv = tl.full((), 1.0 / CAP, tl.float32)
    t = _tanh(x * inv, INTERPRET)
    z = _rounded(cap * t, ROUND)
    prob = tl.exp((z - tl.load(M + i)) - tl.load(S + i))
    dv = (prob - (j == label).to(tl.float32)) * tl.load(DL + i)
    dx = (_rounded(dv, ROUND) * cap) * (1.0 - t * t) * inv
    tl.store(DX + offset, tl.where(label == -100, 0.0, dx), j < V)


class CappedLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, cap, round_cap, predict):
        if x.ndim != 2 or len(x) < 1 or not 0 < x.size(1) <= 32768 or x.numel() >= 2**31:
            raise ValueError("expected nonempty rows with up to 32768 columns and int32 offsets")
        if not x.is_contiguous() or not y.is_contiguous() or y.shape != (len(x),):
            raise ValueError("expected contiguous logits with one label per row")
        if x.dtype not in (torch.float32, torch.bfloat16) or y.dtype != torch.long or y.device != x.device:
            raise ValueError("expected FP32 or BF16 logits and long labels on the same device")
        if not math.isfinite(cap) or cap <= 0 or (round_cap and x.dtype != torch.bfloat16):
            raise ValueError("invalid cap or rounding choice")
        if not x.is_cuda and not INTERPRET:
            raise ValueError("requires a CUDA device or the Triton interpreter")
        n, v = x.shape
        tile = triton.next_power_of_2(v)
        warps = min(16, max(1, tile // 2048))
        loss = x.new_empty(n, dtype=torch.float32)
        pred = y.new_empty(n if predict else 0)
        maximum = torch.empty_like(loss)
        logsum = torch.empty_like(loss)
        _forward[(n,)](
            x, y, loss, pred, maximum, logsum, cap, v, tile, round_cap, predict, INTERPRET, num_warps=warps
        )
        ctx.mark_non_differentiable(pred)
        ctx.save_for_backward(x, y, maximum, logsum)
        ctx.cap = cap
        ctx.round_cap = round_cap
        return loss, pred

    @staticmethod
    def backward(ctx, grad, unused):
        x, y, maximum, logsum = ctx.saved_tensors
        dx = torch.empty_like(x)
        n, v = x.shape
        tile = 1024
        _backward[(n, triton.cdiv(v, tile))](
            x,
            y,
            maximum,
            logsum,
            grad.contiguous(),
            dx,
            ctx.cap,
            v,
            tile,
            ctx.round_cap,
            INTERPRET,
            num_warps=4,
        )
        return dx, None, None, None, None


def capped_loss(x, y, cap, *, round_cap=True, predict=False):
    """Return per-row negative log likelihood and optionally argmax of the capped scores."""
    return CappedLoss.apply(x, y, cap, round_cap, predict)
