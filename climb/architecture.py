"""Matched-size bigram input ablation with explicit accounting for all table rows."""
from dataclasses import dataclass

import torch
from torch import nn

from config import Config
from model import Model

EOS = 32000
SLOTS = 60_928
WIDTH = 16
PAIR_SCHEME = "linear-v2"


@dataclass
class PilotConfig(Config):
    bigram: bool = False


def projection_widths(*, bigram=False, full_kv=False):
    """Allocate the three feed-forward projections and two KV projections at fixed model width."""
    if bigram and full_kv:
        raise ValueError("choose one parameter allocation")
    if full_kv:
        return dict(d_ff=1152, n_kv_heads=8)
    return dict(d_ff=1344 if bigram else 1408, n_kv_heads=2)


def architecture(cfg):
    return BigramModel(cfg) if getattr(cfg, "bigram", False) else Model(cfg)


def pair_slots(previous, current):
    """Indices shared by the model and the offline exposure audit. Use 64-bit inputs."""
    # Both rows together distinguish all vocabulary pairs. Each table on its own
    # intentionally shares rows between many different contexts.
    a = (previous * 1000002 + current * 7919) % SLOTS
    b = (previous * 46337 + current * 130363) % SLOTS
    return a, b


class PairLookup(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.emb_a = nn.Embedding(SLOTS, WIDTH)
        self.emb_b = nn.Embedding(SLOTS, WIDTH)
        self.proj = nn.Linear(2 * WIDTH, dim, bias=False)
        nn.init.normal_(self.emb_a.weight, std=0.02)
        nn.init.normal_(self.emb_b.weight, std=0.02)
        nn.init.zeros_(self.proj.weight)

    def forward(self, ids, previous_token=None, valid=None):
        # No prompt prefix, beginning of a packed window or first real token after
        # left-padding means no pair feature. EOS terminates the previous document.
        prefix = ids.new_full((ids.shape[0], 1), EOS) if previous_token is None else previous_token
        prev = torch.cat((prefix, ids[:, :-1]), dim=1)
        keep = prev != EOS
        if valid is not None:
            keep = keep & valid[:, -ids.shape[1] :]
            if valid.shape[1] > ids.shape[1]:
                keep = keep & valid[:, -(ids.shape[1] + 1) : -1]
            else:
                keep = keep & torch.cat((torch.ones_like(valid[:, :1]), valid[:, :-1]), dim=1)
        a, b = pair_slots(prev.long(), ids.long())
        pair = torch.cat((self.emb_a(a), self.emb_b(b)), dim=-1)
        return self.proj(pair) * keep.unsqueeze(-1)


class History(list):
    """The native attention K/V list plus the final token needed for the next lookup."""

    def __init__(self, kv, previous):
        super().__init__(kv)
        self.previous = previous


class BigramModel(Model):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.pair = PairLookup(cfg.d_model)

    def forward(self, input_ids, pos_offset=None, *, previous_token=None, **kwargs):
        past = kwargs.get("past_key_values")
        if past is not None and previous_token is None:
            previous_token = getattr(past, "previous", None)
            if previous_token is None:
                raise ValueError("A nonempty cache requires the previous token for bigram inference")
        embedding = self.tok_emb(input_ids) + self.pair(
            input_ids, previous_token, kwargs.get("key_padding_mask")
        )
        result = super().forward(input_ids, pos_offset, input_embedding=embedding, **kwargs)
        if kwargs.get("use_cache", False):
            logits, kv = result
            return logits, History(kv, input_ids[:, -1:].clone())
        return result
