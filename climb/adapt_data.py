"""Supervised data and deterministic token-bounded batches for downstream experiments."""
import hashlib
import random
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from climb.choices import (
    SCIENCE,
    corpus_file,
    example,
    log_likelihoods,
    selected_logits,
    tokenize_option,
)
from climb.fetch import ROOT, paths, raw_path
from climb.instruction import Corpus, guarded, identity
from climb.prepare import RESERVED, build_guard


def options(task, row):
    if task in SCIENCE:
        return example(task, row), row["question"]
    if task == "obqa":
        row = dict(row, question=row["question_stem"])
    if task not in ("qasc", "obqa"):
        raise KeyError(task)
    return example("arc_easy", row), row["question"]


def holdout_questions():
    keys = set()
    for task in SCIENCE:
        for split in ("validation", "test"):
            questions = pq.read_table(corpus_file(task, split), columns=["question"]).column(0).to_pylist()
            keys.update(map(identity, questions))
    return keys


@dataclass
class Question:
    pairs: list
    label: int
    chars: list


class Science:
    def __init__(self, task, tok, blocked, guard):
        self.name = task
        self.data = []
        self.lengths = []
        self.widths = []
        stats = Counter()
        signature = hashlib.sha256()
        file = corpus_file(task, "train") if task in SCIENCE else paths(task)[0]
        for row in pq.read_table(file).to_pylist():
            item, q = options(task, row)
            text = item.contexts[0] + " " + " ".join(item.endings)
            key = identity(q)
            if key in blocked or guarded(guard, text):
                stats["duplicate_or_reserved"] += 1
                continue
            if not all(s.strip() for s in item.endings) or any(s in text for s in RESERVED):
                stats["empty_or_special"] += 1
                continue
            if len(set(s.strip().casefold() for s in item.endings)) != len(item.endings):
                stats["repeated_option"] += 1
                continue
            blocked.add(key)
            pairs = [tokenize_option(tok, c, y) for c, y in zip(item.contexts, item.endings, strict=True)]
            length = max(len(x) - 1 for x, _ in pairs)
            if length > 768:
                stats["length"] += 1
                continue
            self.data.append(Question(pairs, item.label, list(map(len, item.endings))))
            self.lengths.append(length)
            self.widths.append(len(pairs))
            signature.update(repr(self.data[-1]).encode())
        self.meta = dict(
            source=task, sha256=signature.hexdigest(), records=len(self.data), excluded=dict(stats)
        )
        if not self.data:
            raise ValueError(f"no usable data for {task}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]


def get_sources(method, spec, *, use_cache=False):
    """Order matters for cross-source deduplication. Repetition is explicit."""
    extra = {
        "tiny" + variant + "_" + style
        for variant in ("", "_more", "_integer", "_decimal", "_number1", "_number2", "_number3")
        for style in ("plain", "named")
    }
    extra.update(("tiny_mixed_a_plain", "tiny_mixed_b_plain"))
    math_pools = {
        *extra,
        "equations",
        "orca",
        "gsm",
        "gsm_aug",
        "math_aug",
        "stories",
        "matched",
        "rephrased",
        "rephrased_equations",
        "agreed",
        "supplement",
    }
    science_pools = {*SCIENCE, "obqa", "qasc"}
    allowed = {"math": math_pools, "science": science_pools}[method]
    weights = {}
    for part in spec.split(","):
        key, _, n = part.partition("*")
        if key not in allowed:
            raise ValueError(f"unknown {method} source {key}")
        if key in weights:
            raise ValueError("use an explicit repetition count")
        weights[key] = int(n or "1")
        if not 1 <= weights[key] <= 12:
            raise ValueError("repetitions must be in 1..12")
    if method == "math":
        return {
            k: Corpus(k, directory=ROOT / "practice") if k in extra else Corpus(k) for k in weights
        }, weights
    if use_cache:
        from climb.cache_science import read

        cached = read(weights)
        if cached is not None:
            return cached, weights
    blocked = holdout_questions()
    tok = Tokenizer.from_file(str(raw_path("released") / "tokenizer.json"))
    guard = build_guard()
    return {k: Science(k, tok, blocked, guard) for k in weights}, weights


def plan(sources, reps, epochs, limit, seed):
    """Shuffle before local length sorting. Shuffle the resulting minibatches independently."""
    rng = random.Random(seed)
    result = []
    for epoch in range(epochs):
        indices = [
            (k, i) for k, source in sources.items() for _ in range(reps[k]) for i in range(len(source))
        ]
        rng.shuffle(indices)
        buckets = []
        for start in range(0, len(indices), 1024):
            block = indices[start : start + 1024]
            block.sort(key=lambda pair: int(sources[pair[0]].lengths[pair[1]]), reverse=True)
            batch = []
            width = cols = 0
            for key, i in block:
                src = sources[key]
                size = src.widths[i] if hasattr(src, "widths") else 1
                n = int(src.lengths[i])
                if n * size > limit:
                    raise ValueError("one example exceeds the token limit")
                if batch and (width + size) * cols > limit:
                    buckets.append(batch)
                    batch = []
                    width = cols = 0
                cols = max(cols, n)
                width += size
                batch.append((key, i))
            if batch:
                buckets.append(batch)
        rng.shuffle(buckets)
        result.extend((epoch, group) for group in buckets)
    return result


def pack_sft(examples, device):
    cols = max(len(x) for x, _ in examples) - 1
    ids = np.zeros((len(examples), cols), dtype=np.int64)
    row, col, labels = [], [], []
    tokens = 0
    for i, (seq, start) in enumerate(examples):
        n = len(seq) - start
        if n <= 0 or start < 1:
            raise ValueError("bad prompt length")
        ids[i, : len(seq) - 1] = seq[:-1]
        row.extend([i] * n)
        col.extend(range(start - 1, len(seq) - 1))
        labels.extend(seq[start:].tolist())
        tokens += len(seq) - 1
    tensors = tuple(torch.as_tensor(x, dtype=torch.long, device=device) for x in (ids, row, col, labels))
    return tensors, tokens


def math_loss(model, examples, *, loss_kernel=False):
    (ids, row, col, labels), tokens = pack_sft(examples, next(model.parameters()).device)
    if loss_kernel:
        from climb.capped_loss import capped_loss

        raw = selected_logits(model, ids, row, col, raw_logits=True)
        costs, pred = capped_loss(raw, labels, model.cfg.logit_softcap, predict=True)
        loss = costs.mean()
    else:
        logits = selected_logits(model, ids, row, col)
        loss = F.cross_entropy(logits.float(), labels)
        pred = logits.detach().argmax(-1)
    stats = {
        "train/answer_nll": loss.detach(),
        "train/token_accuracy": pred.eq(labels).float().mean(),
    }
    return loss, stats, tokens, len(labels)


def ranking_objective(scores, examples, positive_weight):
    """Train on separately presented candidate continuations. No answer positions in prompts."""
    b = len(examples)
    counts = [len(e.pairs) for e in examples]
    width = max(counts)
    device = scores.device
    target = torch.tensor([e.label for e in examples], device=device)
    mask = torch.arange(width, device=device)[None, :] < torch.tensor(counts, device=device)[:, None]
    raw = scores.new_full((b, width), -torch.inf).masked_scatter(mask, scores)
    chars = torch.tensor([e.chars + [1] * (width - len(e.chars)) for e in examples], device=device)
    char_scores = raw / chars
    lengths = torch.tensor([e.pairs[e.label][1] for e in examples], device=device)
    positive = -raw.gather(1, target[:, None]).sum() / lengths.sum()
    rank = 0.6 * F.cross_entropy(raw / 2.0, target) + 0.4 * F.cross_entropy(4 * char_scores, target)
    loss = rank + positive_weight * positive
    stats = {
        "train/rank_loss": rank.detach(),
        "train/answer_nll": positive.detach(),
        "train/acc": raw.detach().argmax(-1).eq(target).float().mean(),
        "train/acc_norm": char_scores.detach().argmax(-1).eq(target).float().mean(),
    }
    return loss, stats


def science_loss(model, examples, positive_weight):
    batch = [(seq, n, i, j) for i, e in enumerate(examples) for j, (seq, n) in enumerate(e.pairs)]
    scores = log_likelihoods(model, batch)
    loss, stats = ranking_objective(scores, examples, positive_weight)
    return loss, stats, sum(len(s) - 1 for s, *_ in batch), sum(n for _, n, *_ in batch)
