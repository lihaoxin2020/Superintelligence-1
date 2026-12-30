"""Batched single-token decoding with preallocated grouped BF16 K/V storage.

Prefill, layers, weights, normalization, rotary embeddings, gating and logits belong to
the original Model. Only the one-query attention routine knows about the static buffers.
No training code or source checkpoint is modified.
"""
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn


class StaticAttention(nn.Module):
    def __init__(self, source, buffers):
        super().__init__()
        self.base = source
        self.batch = buffers

    def forward(self, x, rope, *, pos_ids, v0, **_):
        a = self.base
        b = x.shape[0]
        q = a.q_proj(x).view(b, a.n_heads, 1, a.head_dim)
        k = a.k_proj(x).view(b, a.n_kv_heads, 1, a.head_dim)
        v = a.v_proj(x).view(b, a.n_kv_heads, 1, a.head_dim)
        if a.layer_idx == 0:
            v0 = v
        elif a.use_v_res:
            lam = a.v_lambda.sigmoid().to(v.dtype)
            v = (1.0 - lam) * v + lam * v0
        q = rope(a.q_norm(q), pos_ids=pos_ids)
        k = rope(a.k_norm(k), pos_ids=pos_ids)
        query = q.reshape(b, a.n_kv_heads, a.n_rep, a.head_dim)
        attended = self.attend(query, k, v)
        attended = attended.reshape(b, 1, a.n_heads, a.head_dim)
        if a.use_gate:
            attended = attended * a.g_proj(x).unsqueeze(-1).sigmoid()
        return a.o_proj(attended.flatten(2)), v0, None

    def attend(self, query, k, v):
        cache, a = self.batch, self.base
        keys, vals = cache.slots[a.layer_idx]
        keys.index_copy_(2, cache.cursor, k)
        vals.index_copy_(2, cache.cursor, v)
        mask = cache.local if a.window else cache.valid
        # All query heads in the group have the same single position and visibility.
        # Treat them as a short query axis to avoid repeating K/V four times.
        return F.scaled_dot_product_attention(query, keys, vals, attn_mask=mask, dropout_p=0.0)


class Decoder:
    attention_impl = StaticAttention

    def __init__(self, model, batch, capacity, *, graph=True, temperature=0, stops=(32000, 32007)):
        self.model = model.eval()
        weight = next(model.parameters())
        self.device = weight.device
        self.batch, self.capacity = batch, capacity
        cfg = model.cfg
        if capacity > cfg.max_seq_len or batch < 1 or capacity < 2:
            raise ValueError("invalid decode limits")
        self.enabled = graph and self.device.type == "cuda"
        self.graph = None
        self.warmup = 0
        self.temperature = temperature
        self.stops = tuple(stops)
        self.cursor = torch.zeros(1, device=self.device, dtype=torch.long)
        self.cols = torch.arange(capacity, device=self.device)[None, :]
        self.positions = self.cursor.new_zeros((batch, 1))
        self.first = torch.zeros_like(self.positions)
        self.token = torch.zeros_like(self.positions)
        self.pairs = getattr(cfg, "bigram", False)
        self.previous = torch.zeros_like(self.token)
        self.done = torch.zeros_like(self.positions, dtype=torch.bool)
        shape = (batch, cfg.n_kv_heads, capacity, cfg.d_model // cfg.n_heads)
        self.slots = self.allocate(weight, shape)
        self.attentions = [self.attention_impl(layer.attn, self) for layer in self.model.layers]

    def allocate(self, weight, shape):
        return [(weight.new_zeros(shape), weight.new_zeros(shape)) for _ in self.model.layers]

    def write_prefill(self, past, length, start=0):
        for (k, v), (kb, vb) in zip(past, self.slots, strict=True):
            kb[start : start + len(k), :, :length].copy_(k)
            vb[start : start + len(v), :, :length].copy_(v)

    @contextmanager
    def use_cache(self):
        saved = [layer.attn for layer in self.model.layers]
        try:
            for layer, impl in zip(self.model.layers, self.attentions):
                layer.attn = impl
            yield
        finally:
            for layer, orig in zip(self.model.layers, saved):
                layer.attn = orig

    def choose(self, logits):
        if self.temperature == 0:
            return logits.argmax(dim=-1)
        if self.temperature < 0:
            raise ValueError("negative temperature")
        # Independent Gumbel-max draws from the entire temperature-adjusted vocabulary.
        noise = torch.empty_like(logits, dtype=torch.float32).exponential_()
        return (logits.float() / self.temperature - noise.log()).argmax(dim=-1)

    def accept(self, logits):
        self.token.copy_(self.choose(logits))
        for token in self.stops:
            self.done.logical_or_(self.token == token)

    def prefill(self, prompts):
        length = max(map(len, prompts))
        if not 1 <= len(prompts) <= self.batch or min(map(len, prompts)) == 0 or length > self.capacity:
            raise ValueError("empty or oversize batch")
        # Repeat the final example in unused rows to keep exactly one graph shape.
        padded = prompts + [prompts[-1]] * (self.batch - len(prompts))
        prompt = torch.tensor([[0] * (length - len(p)) + p for p in padded], device=self.device)
        first = torch.tensor([[length - len(p)] for p in padded], device=self.device)
        pos = self.cols[:, :length] - first
        self.first.copy_(first)
        self.cursor.fill_(length)
        self.positions.copy_(length - first)
        self.done.fill_(False)
        self.done[len(prompts) :].fill_(True)

        def last(head, args):
            return (args[0][:, -1:],)

        handle = self.model.lm_head.register_forward_pre_hook(last)
        try:
            logits, past = self.model(
                prompt, pos_ids=pos.clamp_min(0), key_padding_mask=pos >= 0, use_cache=True
            )
        finally:
            handle.remove()
        self.write_prefill(past, length)
        self.previous.copy_(prompt[:, -1:])
        self.accept(logits)
        return logits

    def step(self):
        visible = (self.cols >= self.first) & (self.cols <= self.cursor)
        self.valid = visible[:, None, None, :]
        self.local = (visible & (self.cols > self.cursor - self.model.cfg.sliding_window))[:, None, None, :]
        if self.pairs:
            logits = self.model(self.token, pos_ids=self.positions, previous_token=self.previous)
            self.previous.copy_(self.token)
        else:
            logits = self.model(self.token, pos_ids=self.positions)
        self.accept(logits)
        self.cursor.add_(1)
        self.positions.add_(1)
        return logits

    @torch.inference_mode()
    def generate(self, prompts, max_new, *, include_stop=False):
        """Optionally retain the sampled stop token for policy gradient updates."""
        if not prompts or max_new < 1 or max(map(len, prompts)) + max_new > self.capacity:
            raise ValueError("requested generation does not fit")
        self.prefill(prompts)
        out = self.token.new_empty(self.batch, max_new)
        out[:, 0].copy_(self.token[:, 0])
        used = 1
        with self.use_cache():
            for i in range(1, max_new):
                if self.enabled and self.warmup >= 2:
                    if self.graph is None:
                        self.graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(self.graph):
                            self.step()
                    self.graph.replay()
                else:
                    self.step()
                    self.warmup += 1
                out[:, i].copy_(self.token[:, 0])
                used = i + 1
                if used % 16 == 0 and self.done.all().item():
                    break
        results = []
        self.last_slots = self.batch * used
        for row in out[: len(prompts), :used].tolist():
            cut = next((i for i, v in enumerate(row) if v in self.stops), len(row))
            results.append(row[: cut + int(include_stop)])
        return results
