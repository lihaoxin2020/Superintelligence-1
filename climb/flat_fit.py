"""Compile the same supervised batches with fixed shapes and independent attention segments."""

import math

import numpy as np
import torch

from climb.instruction import MAX_LEN
from climb.projections import enable_packing
from climb.varlen import Segments


def flatten(examples, positions, segments, max_length=MAX_LEN):
    """Preserve original order, start positions, shifted labels and individual sequence boundaries."""
    if not examples or min(positions, segments, max_length) <= 0:
        raise ValueError("invalid batch bounds")
    size = sum(len(seq) - 1 for seq, _ in examples)
    if size > positions or len(examples) + math.ceil((positions - size) / max_length) > segments:
        raise ValueError("batch exceeds fixed capacity")
    batch = np.zeros((3, positions), dtype=np.int64)
    inputs, labels, indices = batch
    labels.fill(-100)
    cu = np.full(segments + 1, positions, dtype=np.int32)
    cu[0] = 0
    offset = count = 0
    local = np.arange(max_length, dtype=np.int64)
    for i, (seq, start) in enumerate(examples, 1):
        length = len(seq) - 1
        if not 1 <= start <= length <= max_length:
            raise ValueError("invalid example length or start")
        end = offset + length
        inputs[offset:end] = seq[:-1]
        indices[offset:end] = local[:length]
        labels[offset + start - 1 : end] = seq[start:]
        count += len(seq) - start
        cu[i] = end
        offset = end
    for i, split in enumerate(range(size + max_length, positions, max_length), len(examples) + 1):
        cu[i] = split
    return batch, cu, size, count


def forward(model, batch, cu, max_length=MAX_LEN):
    from climb.capped_loss import capped_loss

    mask = Segments(cu, -1, max_length)
    raw = model(
        batch[0:1],
        pos_ids=batch[2:3],
        block_masks=(mask, mask),
        raw_logits=True,
    )
    labels = batch[1]
    nll, pred = capped_loss(raw.flatten(0, 1), labels, model.cfg.logit_softcap, predict=True)
    valid = labels.ne(-100).sum()
    loss = nll.sum() / valid
    accuracy = pred.eq(labels).sum().float() / valid
    return loss, accuracy


class FlatFit:
    """Use only when even the longest individual sequence fits in the local window."""

    def __init__(self, model, positions, max_examples):
        cfg = model.cfg
        if getattr(cfg, "bigram", False) or cfg.max_seq_len < MAX_LEN:
            raise ValueError("requires standard token inputs and sufficient context")
        if 0 < cfg.sliding_window < MAX_LEN:
            raise ValueError("shorter sliding windows require independent local attention")
        if positions < MAX_LEN or max_examples <= 0:
            raise ValueError("batch capacity is too small")
        self.positions = positions
        # Reserve space for the worst padding suffix, split into bounded ignored segments.
        self.segments = math.ceil((max_examples + math.ceil(positions / MAX_LEN)) / 32) * 32
        self.device = next(model.parameters()).device
        self.model = enable_packing(model)
        self.compute = torch.compile(forward, dynamic=False, fullgraph=True)

    def __call__(self, examples):
        values, cu, size, count = flatten(examples, self.positions, self.segments)
        loss, accuracy = self.compute(
            self.model, torch.from_numpy(values).to(self.device), torch.from_numpy(cu).to(self.device)
        )
        return (
            loss,
            {"train/answer_nll": loss.detach(), "train/token_accuracy": accuracy.detach()},
            size,
            count,
        )
