"""Keep a frozen parent's distributions on a sample from training text during adaptation."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from climb.choices import selected_logits
from climb.fetch import ROOT, digest
from climb.runtime import EOS

STREAM = "quota-500000000-1337"
ROWS, WIDTH, TARGETS = 4, 512, 256


def sample(buf, seed, step):
    """Draw a fresh deterministic set of windows. Allow random access after resume."""
    if step < 1 or len(buf) < WIDTH:
        raise ValueError("invalid step or replay stream")
    rng = np.random.Generator(np.random.PCG64([seed, step, 0x5245504C]))
    starts = rng.integers(0, len(buf) - WIDTH + 1, size=ROWS)
    ids = np.stack([buf[i : i + WIDTH] for i in starts]).astype(np.int64)
    eligible = np.flatnonzero(ids != EOS)
    if len(eligible) < TARGETS:
        raise ValueError("too many EOS positions in replay windows")
    positions = np.sort(rng.choice(eligible, size=TARGETS, replace=False))
    row, col = np.divmod(positions, WIDTH)
    return ids, row, col


class Replay:
    def __init__(self, seed):
        file = ROOT / "corpus" / STREAM / "train.u16"
        expected = json.loads(Path(__file__).with_name("fingerprints.json").read_text())["train"][STREAM]
        if digest(file) != expected:
            raise ValueError("invalid replay source")
        # Exclude the trailing lookahead element.
        self.buf = np.memmap(file, dtype="<u2", mode="r")[:-1]
        self.seed = seed
        self.meta = dict(
            stream=STREAM,
            sha256=expected,
            seed=seed,
            rng="PCG64-v1",
            rows=ROWS,
            width=WIDTH,
            positions=ROWS * WIDTH,
            targets=TARGETS,
        )

    def __getitem__(self, step):
        return sample(self.buf, self.seed, step)


def parent_kl(model, parent, batch, *, block_masks=None):
    """Forward KL from the fixed parent to the adapting model, in nats per selected token."""
    device = next(model.parameters()).device
    ids, row, col = (torch.as_tensor(a, dtype=torch.long, device=device) for a in batch)
    mask = dict(eos_token_id=EOS) if block_masks is None else dict(block_masks=block_masks)
    with torch.no_grad():
        frozen = selected_logits(parent, ids, row, col, **mask)
        logp = F.log_softmax(frozen.float(), dim=-1)
    trainable = selected_logits(model, ids, row, col, **mask)
    logq = F.log_softmax(trainable.float(), dim=-1)
    return F.kl_div(logq, logp, reduction="batchmean", log_target=True)
