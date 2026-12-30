"""Optional variable-length FlashAttention for a throughput replay on packed documents."""

from typing import NamedTuple

import numpy as np
import torch

EOS = 32000


def offsets(ids, batch, seq, capacity=0):
    """Return start positions including zero and the end of the last row.

    EOS belongs to the document that it terminates. Split at every row even if the
    document continues, and keep a short final batch's padding separate after EOS.
    Repeated terminal offsets describe empty segments for compilation with static sizes.
    """
    size = batch * seq
    if batch <= 0 or seq <= 0 or not 0 < len(ids) <= size or ids.ndim != 1 or capacity < 0:
        raise ValueError("invalid packed input dimensions")
    boundaries = np.zeros(size, dtype=bool)
    boundaries[: len(ids)] = ids == EOS
    boundaries[seq - 1 :: seq] = True
    ends = np.flatnonzero(boundaries) + 1
    count = len(ends)
    if capacity:
        count = ((count + capacity - 1) // capacity) * capacity
    cu = np.full(count + 1, size, dtype=np.int32)
    cu[0] = 0
    cu[1 : 1 + len(ends)] = ends
    return cu


class Segments(NamedTuple):
    cu: torch.Tensor
    left: int
    max_length: int = 0

    def attend_documents(self, q, k, v):
        from torch.nn.attention.varlen import varlen_attn

        batch, heads, seq, dim = q.shape
        if q.dtype not in (torch.bfloat16, torch.float16) or q.dtype != k.dtype or k.dtype != v.dtype:
            raise ValueError("expected half-precision Q, K, V of the same dtype")

        def flat(x):
            return x.transpose(1, 2).reshape(batch * seq, -1, dim)

        maximum = self.max_length or seq
        out = varlen_attn(
            flat(q),
            flat(k),
            flat(v),
            self.cu,
            self.cu,
            maximum,
            maximum,
            window_size=(self.left, 0),
            enable_gqa=heads != k.shape[1],
        )
        return out.view(batch, seq, heads, dim).transpose(1, 2)


def packed_masks(buf, cursor, length, micro, seq, window, device, capacity):
    width = micro * seq
    if not 0 < length <= len(buf) - 1 - cursor or cursor < 0 or window < 1:
        raise ValueError("invalid data slice or attention window")
    # Computing boundaries on the original CPU stream avoids a device synchronization.
    for start in range(cursor, cursor + length, width):
        part = buf[start : min(start + width, cursor + length)]
        indices = offsets(part, micro, seq, capacity)
        cu = torch.from_numpy(indices).to(device)
        # Left and right extents are inclusive. Width W includes the current token.
        yield Segments(cu, -1), Segments(cu, window - 1)
