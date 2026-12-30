"""Experimental BF16 and E4M3 cache backends for a single-query speed comparison.

One program reads the four query heads sharing one KV head. Both paths perform
BF16 attention with an FP32 softmax. Only storage and the associated conversions
differ. This module is never selected by the benchmark scoring harness.
"""

import os

import torch
import triton
import triton.language as tl

from climb.decode import Decoder, StaticAttention

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"


def quantize_reference(values):
    """Per-token, per-head E4M3, with one BF16 scale for each 64-element vector."""
    scale = (values.float().abs().amax(dim=-1) / 448.0).clamp_min(1e-20).bfloat16()
    payload = (values.float() / scale.float().unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
    return payload, scale


def dequantize_reference(payload, scale):
    return (payload.float() * scale.unsqueeze(-1).float()).bfloat16()


@triton.jit
def _store(x, buffer, scales, rows, d, valid, FP8: tl.constexpr):
    if FP8:
        x32 = x.to(tl.float32)
        scale = tl.maximum(tl.max(tl.abs(x32), axis=1) / 448.0, 1.0e-20).to(tl.bfloat16)
        tl.store(scales + rows, scale, valid)
        scaled = tl.div_rn(x32, scale.to(tl.float32)[:, None])
        # The ordinary Triton cast on SM89 first truncates to FP16. Near an
        # E4M3 midpoint that can select the wrong side. Round directly from FP32.
        packed = tl.inline_asm_elementwise(
            asm="""
            {
              .reg .b16 lo, hi;
              cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;
              cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;
              mov.b32 $0, {lo, hi};
            }
            """,
            constraints="=r,f,f,f,f",
            args=[scaled],
            dtype=tl.uint8,
            is_pure=True,
            pack=4,
        )
        x = packed.to(tl.float8e4nv, bitcast=True)
    tl.store(buffer + rows[:, None] * 64 + d[None, :], x, valid[:, None])


@triton.jit
def _append(
    K,
    V,
    KB,
    VB,
    KS,
    VS,
    POS,
    ROWS: tl.constexpr,
    LENGTH: tl.constexpr,
    CAP: tl.constexpr,
    FP8: tl.constexpr,
    TILE: tl.constexpr,
):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = i < ROWS
    d = tl.arange(0, 64)
    offset = i[:, None] * 64 + d[None, :]
    k = tl.load(K + offset, valid[:, None], other=0.0)
    v = tl.load(V + offset, valid[:, None], other=0.0)
    head = i // LENGTH
    column = tl.load(POS).to(tl.int32) + i % LENGTH
    rows = head * CAP + column
    write = valid & (column >= 0) & (column < CAP)
    _store(k, KB, KS, rows, d, write, FP8)
    _store(v, VB, VS, rows, d, write, FP8)


@triton.jit
def _read(buffer, scales, rows, d, valid, FP8: tl.constexpr):
    x = tl.load(buffer + rows[:, None] * 64 + d[None, :], valid[:, None], other=0.0)
    if FP8:
        scale = tl.load(scales + rows, valid, other=0.0)
        x = (x.to(tl.float32) * scale.to(tl.float32)[:, None]).to(tl.bfloat16)
    return x


@triton.jit
def _attention(
    Q,
    KB,
    VB,
    KS,
    VS,
    POS,
    STARTS,
    OUT,
    HEADS: tl.constexpr,
    CAP: tl.constexpr,
    WINDOW: tl.constexpr,
    FP8: tl.constexpr,
    TILE: tl.constexpr,
    INTERPRET: tl.constexpr,
):
    bh = tl.program_id(0)
    batch = bh // HEADS
    end = tl.minimum(CAP, tl.load(POS).to(tl.int32) + 1)
    begin = tl.maximum(0, tl.load(STARTS + batch).to(tl.int32))
    if WINDOW > 0:
        begin = tl.maximum(begin, end - WINDOW)
    h = tl.arange(0, 16)
    d = tl.arange(0, 64)
    qoffset = (bh * 4 + h[:, None]) * 64 + d[None, :]
    q = tl.load(Q + qoffset, h[:, None] < 4, other=0.0)
    maximum = tl.full((16,), -float("inf"), tl.float32)
    divisor = tl.full((16,), 0.0, tl.float32)
    acc = tl.full((16, 64), 0.0, tl.float32)
    for start in tl.range(begin, end, TILE):
        pos = start + tl.arange(0, TILE)
        valid = pos < end
        rows = bh * CAP + pos
        key = _read(KB, KS, rows, d, valid, FP8)
        value = _read(VB, VS, rows, d, valid, FP8)
        # The scale 1/sqrt(64) accompanies the change to base-2 exponentials.
        scores = tl.dot(q, tl.trans(key), input_precision="ieee") * (1.4426950408889634 / 8.0)
        scores = tl.where(valid[None, :], scores, -float("inf"))
        peak = tl.maximum(maximum, tl.max(scores, axis=1))
        alpha = tl.exp2(maximum - peak)
        weights = tl.exp2(scores - peak[:, None])
        divisor = divisor * alpha + tl.sum(weights, axis=1)
        acc = acc * alpha[:, None]
        if INTERPRET:
            acc = tl.dot(weights, value, acc, input_precision="ieee")
        else:
            acc = tl.dot(weights.to(tl.bfloat16), value, acc, input_precision="ieee")
        maximum = peak
    tl.store(OUT + qoffset, acc / divisor[:, None], h[:, None] < 4)


class Store:
    def __init__(self, shape, device, *, fp8=False):
        if (
            len(shape) != 4
            or shape[-1] != 64
            or min(shape) <= 0
            or shape[0] * shape[1] * shape[2] * 64 >= 2**31
        ):
            raise ValueError("requires nonempty 64-wide KV heads within int32 offsets")
        self.batch, self.heads, self.capacity, _ = shape
        self.fp8 = fp8
        self.device = torch.device(device)
        if self.device.type != "cuda" and not (INTERPRET and not fp8):
            raise ValueError("use CUDA, or the FP32 interpreter for a formula check")
        self.compute = torch.float32 if INTERPRET else torch.bfloat16
        dtype = torch.float8_e4m3fn if fp8 else self.compute
        self.payload = tuple(torch.zeros(shape, device=device, dtype=dtype) for _ in range(2))
        self.scales = (
            tuple(torch.zeros(shape[:-1], device=device, dtype=torch.bfloat16) for _ in range(2))
            if fp8
            else ()
        )
        self.device = self.payload[0].device

    @property
    def nbytes(self):
        return sum(buf.numel() * buf.element_size() for buf in self.payload + self.scales)

    def check_index(self, index, n):
        if (
            index.device != self.device
            or index.dtype not in (torch.int32, torch.int64)
            or index.numel() != n
            or not index.is_contiguous()
        ):
            raise ValueError("expected a contiguous cursor or first-position index on the same device")

    def append(self, k, v, pos, start=0):
        if k.ndim != 4 or k.shape != v.shape or k.size(1) != self.heads or k.size(-1) != 64:
            raise ValueError("KV shape mismatch")
        b, h, length, d = k.shape
        if not 0 < length <= self.capacity or b < 1 or start < 0 or start + b > self.batch:
            raise ValueError("invalid cache extent")
        if any(t.dtype != self.compute or t.device != self.device for t in (k, v)):
            raise ValueError("KV dtype or device mismatch")
        self.check_index(pos, 1)
        count = b * h * length
        buffers = [buf[start : start + b] for buf in self.payload + self.scales]
        if not self.fp8:
            buffers += [None, None]
        _append[(triton.cdiv(count, 16),)](
            k.contiguous(),
            v.contiguous(),
            *buffers,
            pos,
            count,
            length,
            self.capacity,
            self.fp8,
            16,
            num_warps=4,
        )

    def attend(self, q, pos, first, window):
        if q.shape != (self.batch, self.heads, 4, 64) or window < 0:
            raise ValueError("expected four 64-wide queries per KV head and a nonnegative window")
        if q.dtype != self.compute or q.device != self.device:
            raise ValueError("query dtype or device mismatch")
        self.check_index(pos, 1)
        self.check_index(first, self.batch)
        out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        scales = self.scales or (None, None)
        _attention[(self.batch * self.heads,)](
            q.contiguous(),
            *self.payload,
            *scales,
            pos,
            first,
            out,
            self.heads,
            self.capacity,
            window,
            self.fp8,
            64,
            INTERPRET,
            num_warps=4,
            num_stages=2,
        )
        return out


class TrialAttention(StaticAttention):
    def attend(self, query, k, v):
        a, cache = self.base, self.batch
        store = cache.slots[a.layer_idx]
        store.append(k, v, cache.cursor)
        return store.attend(query, cache.cursor, cache.first, a.window)


class TrialDecoder(Decoder):
    attention_impl = TrialAttention

    def __init__(self, model, batch, capacity, *, fp8, **options):
        cfg = model.cfg
        if cfg.d_model != cfg.n_heads * 64 or cfg.n_heads != cfg.n_kv_heads * 4:
            raise ValueError("expected width 64 and grouped attention with four queries per KV head")
        self.fp8 = fp8
        super().__init__(model, batch, capacity, **options)

    def allocate(self, weight, shape):
        return [Store(shape, weight.device, fp8=self.fp8) for _ in self.model.layers]

    def write_prefill(self, past, length, start=0):
        zero = torch.zeros_like(self.cursor)
        for (k, v), slot in zip(past, self.slots, strict=True):
            if k.size(2) != length:
                raise ValueError("prefix length mismatch")
            slot.append(k, v, zero, start)
