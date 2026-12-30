"""Transpose complete groups of training sequences, including their one-step lookahead."""

import hashlib
import math

import numpy as np
import torch

from climb.runtime import EOS

SCHEME = "stable-transpose-v1"


def matrix(total, batch, length, warmup, switch, stable_end):
    """Return the source row at every output location. Only full updates have row IDs."""
    if (
        min(total, batch, length) < 1
        or not 0 <= warmup <= stable_end <= math.ceil(total / (batch * length))
        or not 0 <= switch <= total
    ):
        raise ValueError("invalid dimensions or schedule")
    width = batch * length
    count = total // width
    order = np.arange(count * batch, dtype="<i8").reshape(count, batch)
    blocks = []
    for a, b in ((0, switch // width), (math.ceil(switch / width), count)):
        for first in range(max(warmup, a), min(b, stable_end) - batch + 1, batch):
            region = order[first : first + batch]
            region[:] = region.T.copy()
            blocks.append(first)
    return order, blocks


def settings(cfg):
    batch = cfg["micro_batch_size"] * cfg["grad_accum_steps"]
    seq = cfg["max_seq_len"]
    n = cfg["total_tokens"]
    steps = math.ceil(n / (batch * seq))
    warm = cfg["warmup_steps"]
    cooldown = int(steps * cfg["cooldown_fraction"])
    if not 0 < cooldown < steps - warm:
        raise ValueError("row transposition needs a constant-rate interval")
    return n, batch, seq, warm, int(n * cfg["phase1_fraction"]), steps - cooldown


def plan(cfg):
    n, batch, seq, warm, boundary, end = settings(cfg)
    order, blocks = matrix(n, batch, seq, warm, boundary, end)
    if not blocks:
        raise ValueError("no complete squares")
    return order, dict(
        scheme=SCHEME,
        first_steps=[v + 1 for v in blocks],
        side=batch,
        seq=seq,
        sha256=hashlib.sha256(order.tobytes()).hexdigest(),
    )


def shuffled_batch(buf, row_ids, seq, micro, device):
    """Gather 2,049 adjacent tokens per sequence. Only inputs and labels have length 2,048."""
    batch = len(row_ids)
    if batch % micro or batch == 0:
        raise ValueError("row count must be divisible by microbatch size")
    host = np.empty((batch, seq + 1), dtype=np.int64)
    for j, i in enumerate(row_ids):
        first = int(i) * seq
        host[j] = buf[first : first + seq + 1]
    valid = batch * seq - int(np.count_nonzero(host[:, :-1] == EOS))
    if valid == 0:
        raise ValueError("no supervised positions")
    window = torch.from_numpy(host).to(device)
    x = window[:, :-1].contiguous().view(-1, micro, seq)
    y = window[:, 1:].contiguous().view_as(x)
    y.masked_fill_(x == EOS, -100)
    return x, y, batch * seq, valid


def positions(order, step):
    """Zero-based step. Leave the ordinary loader in use for all unchanged batches."""
    if 0 <= step < len(order) and order[step, 0] != step * order.shape[1]:
        return order[step]
    if 0 <= step < len(order) and order[step, -1] != (step + 1) * order.shape[1] - 1:
        return order[step]
    return None


def independent_counts(stream, cfg, record):
    """Compute expected IDs with scalar indexing independent of NumPy transpose."""
    n, batch, seq, warm, switch, end = settings(cfg)
    order, expected = plan(cfg)
    if expected != record or len(stream) != n + 1:
        raise ValueError("row plan changed")
    if not np.array_equal(np.sort(order, axis=None), np.arange(order.size)):
        raise ValueError("not a permutation")
    width = batch * seq
    counts = np.empty(len(order), dtype=np.int64)
    for step, ids in enumerate(order):
        offset = 0 if step * width < switch else math.ceil(switch / width)
        first = max(warm, offset)
        a = first + ((step - first) // batch) * batch
        b = a + batch
        active = (
            step >= warm and b <= end and b <= len(order) and (b * width <= switch or a * width >= switch)
        )
        want = [(a + j) * batch + step - a if active else step * batch + j for j in range(batch)]
        if not np.array_equal(want, ids):
            raise ValueError("unexpected source sequence")
        counts[step] = width - sum(
            int(np.count_nonzero(stream[v * seq : (v + 1) * seq] == EOS)) for v in want
        )
    return counts
