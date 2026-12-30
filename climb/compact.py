"""Reduce the decode batch as responses finish. No request ever shares another request's history."""

import torch

PERIOD = 16


def widths(batch, minimum):
    if batch <= 0 or minimum <= 0 or minimum > batch or batch & (batch - 1) or minimum & (minimum - 1):
        raise ValueError("batch and minimum must be ordered powers of two")
    result = [batch]
    while result[-1] > minimum:
        result.append(result[-1] // 2)
    return result


def slots(lengths, minimum):
    """Reconstruct active tensor sizes directly from retained sample lengths."""
    sizes = widths(len(lengths), minimum)
    if min(lengths) <= 0:
        raise ValueError("empty response")
    limit = max(lengths)
    total = 0
    for start in range(0, limit, PERIOD):
        live = sum(n > start for n in lengths)
        total += min(n for n in sizes if n >= live) * PERIOD
    return total


def transfer(old, new, indices):
    """Gather into a smaller independent cache. Preserve all raw FP8 bit patterns and scales."""
    if (
        old.batch <= new.batch
        or indices.shape != (new.batch,)
        or old.fp8 != new.fp8
        or old.capacity != new.capacity
    ):
        raise ValueError("incompatible cache dimensions")
    new.cursor.copy_(old.cursor)
    for key in ("positions", "first", "token", "previous", "done"):
        torch.index_select(getattr(old, key), 0, indices, out=getattr(new, key))
    for a, b in zip(old.slots, new.slots, strict=True):
        for src, dst in zip(a.payload + a.scales, b.payload + b.scales, strict=True):
            if src.dtype != dst.dtype:
                raise ValueError("incompatible cache storage")
            if src.dtype == torch.float8_e4m3fn:
                src, dst = src.view(torch.uint8), dst.view(torch.uint8)
            torch.index_select(src, 0, indices, out=dst)


def advance(dec):
    if dec.enabled and dec.warmup >= 2:
        if dec.graph is None:
            dec.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(dec.graph):
                dec.step()
        dec.graph.replay()
    else:
        dec.step()
        dec.warmup += 1


class CompactDecoder:
    """One static decoder per width. Keep every layer's K/V state in the same request order."""

    def __init__(self, model, batch, capacity, *, fp8, minimum, **options):
        from climb.kv_kernel import TrialDecoder

        self.batch = batch
        self.minimum = minimum
        self.decoders = {
            size: TrialDecoder(model, size, capacity, fp8=fp8, **options) for size in widths(batch, minimum)
        }
        self.origin = torch.arange(batch, device=self.decoders[batch].device)

    @torch.inference_mode()
    def generate(self, prompts, max_new, *, include_stop=False, replay=None):
        dec = self.decoders[self.batch]
        if (
            len(prompts) != self.batch
            or max_new < PERIOD
            or max_new % PERIOD
            or max(map(len, prompts)) + max_new > dec.capacity
        ):
            raise ValueError("require full prompts and a fitting multiple of 16 decoded steps")
        if replay is not None:
            expected, lengths = replay
            if expected.shape != (max_new, self.batch) or lengths.shape != (self.batch,):
                raise ValueError("replay shape")
        logical = self.origin
        out = dec.token.new_zeros(max_new, self.batch)
        dec.prefill(prompts)
        work = used = 0
        while used < max_new:
            with dec.use_cache():
                for i in range(used, used + PERIOD):
                    if i:
                        advance(dec)
                    sample = dec.token[:, 0]
                    if replay is not None:
                        sample.copy_(expected[i].index_select(0, logical))
                    out[i].index_copy_(0, logical, sample)
            used += PERIOD
            work += PERIOD * dec.batch
            if used == max_new:
                break
            if replay is not None:
                dec.done[:, 0].copy_(lengths.index_select(0, logical) <= used)
            count = dec.batch - int(dec.done.sum().item())
            if not count:
                break
            if count <= dec.batch // 2 and dec.batch > self.minimum:
                next_size = max(self.minimum, 1 << (count - 1).bit_length())
                smaller = self.decoders[next_size]
                # Distinct indices also for filler rows. They cannot overwrite another response.
                keep = torch.argsort(dec.done[:, 0].to(torch.int32), stable=True)[:next_size]
                transfer(dec, smaller, keep)
                logical = logical.index_select(0, keep)
                dec = smaller
        self.last_slots = work
        results = []
        for row in out[:used].T.tolist():
            end = next((i for i, v in enumerate(row) if v in dec.stops), len(row))
            results.append(row[: end + int(include_stop)])
        return results
