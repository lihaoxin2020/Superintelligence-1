"""Deterministic math groups, terminal rewards and leave-one-out sequence advantages."""
import hashlib
import random
import re

import numpy as np

from climb.math_eval import STOPS
from climb.near_math import protected, user_text, words
from climb.preferences import audited_pools
from climb.prepare import tokenizer
from climb.verify import ensure
from grpo import _extract_boxed, _has_think_format, extract_answer

FORMAT = "leave-one-out-v1"
PAD = 65535


def passes(batches, epochs, rng):
    """Preserve the first pass exactly, then reshuffle whole length buckets on each return."""
    ensure(isinstance(epochs, int) and not isinstance(epochs, bool) and epochs >= 1, "invalid passes")
    order = list(batches)
    stream = order.copy()
    for _ in range(1, epochs):
        rng.shuffle(order)
        stream.extend(order)
    return stream


def question_groups(pools, count, width, seed, maximum, epochs=1):
    ensure(width > 0 and count % width == 0 and count >= width, "invalid question count")
    sources = audited_pools(pools)
    tok = tokenizer()
    held, _ = protected(tok)
    ids = [(k, i) for k, source in sources.items() for i in range(len(source))]
    rng = random.Random(seed)
    rng.shuffle(ids)
    seen = set()
    data = []
    for key, index in ids:
        seq, start = sources[key][index]
        if start > maximum:
            continue
        answer = extract_answer(tok.decode(seq[start:].tolist(), skip_special_tokens=True))
        if not answer or not re.fullmatch(r"\d{1,6}", answer):
            continue
        prompt = seq[:start].tolist()
        text = user_text(tok, prompt)
        shape = words(text)
        if not shape or shape in seen or held.match(text):
            continue
        seen.add(shape)
        data.append((prompt, answer, key, index))
        if len(data) == count:
            break
    ensure(len(data) == count, "insufficient distinct prompts")
    data.sort(key=lambda row: len(row[0]))
    batches = [data[i : i + width] for i in range(0, count, width)]
    rng.shuffle(batches)
    batches = passes(batches, epochs, rng)
    stamp = hashlib.sha256()
    for batch in batches:
        for row in batch:
            stamp.update(repr(row).encode())
            stamp.update(b"\n")
    config = dict(prompt_hash=stamp.hexdigest(), corpora={k: v.meta["digests"] for k, v in sources.items()})
    return tok, batches, config


def reward(text, target, finished):
    answer = extract_answer(text)
    valid = bool(
        finished
        and answer
        and _has_think_format(text)
        and _extract_boxed(text)
        and text.count("<think>") == text.count("</think>") == text.count("\\boxed{") == 1
    )
    return int(valid and answer == target), int(valid), int(answer == target)


def leave_one_out(scores):
    y = np.asarray(scores, dtype=np.float64)
    ensure(
        y.ndim == 2 and y.shape[0] > 0 and y.shape[1] > 1 and np.isin(y, [0, 1]).all(),
        "invalid reward matrix",
    )
    return (y * y.shape[1] - y.sum(1, keepdims=True)) / (y.shape[1] - 1)


def grade(batch, outputs, tok, draws, limit, *, minimum=None):
    ensure(len(batch) * draws == len(outputs) > 0, "incomplete rollout batch")
    ratings = []
    generated = stopped = 0
    for i, row in enumerate(outputs):
        ensure(row and len(row) <= limit and min(row) >= 0 and max(row) < 32064, "invalid generated token")
        terminal = row[-1] in STOPS
        ensure(
            not any(x in STOPS for x in row[:-1]) and (terminal or len(row) == limit), "bad stopping time"
        )
        tokens = row[:-1] if terminal else row
        text = tok.decode(tokens, skip_special_tokens=False)
        ratings.append(reward(text, batch[i // draws][1], terminal))
        generated += len(row)
        stopped += terminal
    a = np.asarray(ratings, dtype=np.int32)
    y = a[:, 0].reshape(len(batch), draws)
    advantages = leave_one_out(y)
    mixed = int(np.sum(advantages[:, 0] != 0))
    ids = np.flatnonzero(advantages.ravel()).tolist()
    ids.sort(key=lambda i: len(batch[i // draws][0]) + len(outputs[i]))
    pairs = []
    labels = positions = 0
    for i in ids:
        prefix = batch[i // draws][0]
        answer = outputs[i]
        pairs.append(((prefix + answer, len(prefix)), float(advantages.ravel()[i])))
        labels += len(answer)
        positions += len(prefix) + len(answer) - 1
    # Derive executed batch sizes from lengths alone. A finished row can still be padding.
    if minimum is None:
        work = min(limit, ((max(map(len, outputs)) + 15) // 16) * 16) * len(outputs)
    else:
        from climb.compact import slots

        ensure(limit % 16 == 0, "partial compaction period")
        work = slots(list(map(len, outputs)), minimum)
    stats = {
        "rollout/generated": generated,
        "rollout/slots": work,
        "rollout/stopped": stopped,
        "rollout/rewarded": int(y.sum()),
        "rollout/valid": int(a[:, 1].sum()),
        "rollout/raw_correct": int(a[:, 2].sum()),
        "rollout/mixed": mixed,
        "rollout/reward": float(y.mean()),
        "rollout/any_correct": float(y.max(1).mean()),
        "rollout/mean_length": generated / len(outputs),
        "rollout/batch": len(outputs),
        "train/batch_examples": len(pairs),
        "train/response_tokens": labels,
        "train/positions": positions,
    }
    ensure(mixed * draws == len(pairs), "wrong group split")
    return pairs, stats


def batches(pairs, limit):
    """Pack sorted completions. One optimization step spans all resulting microbatches."""
    group = []
    for pair in pairs:
        width = len(pair[0][0]) - 1
        ensure(1 <= width <= limit, "completion too long")
        if (len(group) + 1) * width > limit:
            yield group
            group = []
        group.append(pair)
    if group:
        yield group


def archive(rows, limit):
    matrix = np.full((len(rows), limit), PAD, dtype="<u2")
    for j, seq in enumerate(rows):
        ensure(0 < len(seq) <= limit and 0 <= min(seq) <= max(seq) < PAD, "invalid archived sequence")
        matrix[j, : len(seq)] = seq
    return matrix


def unpack(matrix):
    mask = matrix != PAD
    sizes = mask.sum(1)
    ensure((mask == (np.arange(matrix.shape[1]) < sizes[:, None])).all(), "noncontiguous archive")
    return [row[:n].tolist() for row, n in zip(matrix, sizes, strict=True)]
