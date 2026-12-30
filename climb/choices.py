"""Local zero-shot multiple-choice evaluation on fixed data snapshots."""
import argparse
import re
import time
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from climb.checkpoint import development_snapshot, load_model, run_dir
from climb.fetch import SOURCES, digest, paths, raw_path
from climb.runtime import Journal, revision, write_json

SCIENCE = ("arc_easy", "arc_challenge", "sciq")
TEST = SCIENCE + ("hellaswag", "winogrande", "piqa")
HEADLINE = dict(arc_easy="acc", arc_challenge="acc_norm", sciq="acc")
VERSION = "choices-v1"


@dataclass
class Item:
    contexts: list[str]
    endings: list[str]
    label: int


def clean_swag(text):
    # Match the HellaSwag harness cleanup of WikiHow markup.
    clean = text.strip().replace(" [title]", ". ")
    return re.sub(r"\[.*?\]", "", clean).replace("  ", " ")


def example(task, row):
    if task.startswith("arc_"):
        opts = row["choices"]
        answer = opts["label"].index(row["answerKey"])
        endings = opts["text"]
        prompt = "Question: " + row["question"] + "\nAnswer:"
    elif task == "sciq":
        prompt = row["support"].lstrip() + "\nQuestion: " + row["question"] + "\nAnswer:"
        endings = [row[f"distractor{i}"] for i in (1, 2, 3)] + [row["correct_answer"]]
        answer = 3
    elif task == "piqa":
        prompt = "Question: " + row["goal"] + "\nAnswer:"
        endings = [row["sol1"], row["sol2"]]
        answer = int(row["label"])
    elif task == "hellaswag":
        prompt = clean_swag(row["activity_label"] + ": " + row["ctx_a"] + " " + row["ctx_b"].capitalize())
        endings = [clean_swag(text) for text in row["endings"]]
        answer = int(row["label"])
    elif task == "winogrande":
        before, after = row["sentence"].split("_", 1)
        return Item(
            [before + row[k] for k in ("option1", "option2")], [after.strip()] * 2, int(row["answer"]) - 1
        )
    else:
        raise KeyError(task)
    return Item([prompt] * len(endings), endings, answer)


def corpus_file(task, split):
    if split not in ("train", "validation", "test"):
        raise ValueError(split)
    if task.startswith("arc_"):
        subset = {"arc_easy": "ARC-Easy", "arc_challenge": "ARC-Challenge"}[task]
        files = [p for p in paths("arc") if p.parent.name == subset]
    else:
        files = paths(task)
    matches = [p for p in files if p.name.startswith(split + "-") or p.parent.name == split]
    if len(matches) != 1:
        raise ValueError(f"Missing or ambiguous file for {task}, {split}")
    return matches[0]


def read_items(task, split):
    return [example(task, row) for row in pq.read_table(corpus_file(task, split)).to_pylist()]


def tokenize_option(tok, context, ending, limit=2048):
    # Joint encoding is essential for SentencePiece. Separately encoding the leading space
    # can add an unwanted token and favor a different answer.
    prefix = context.rstrip()
    suffix = context[len(prefix) :] + " " + ending
    left = tok.encode(prefix, add_special_tokens=False).ids
    whole = tok.encode(prefix + suffix, add_special_tokens=False).ids
    if not left or len(whole) <= len(left) or whole[: len(left)] != left:
        raise ValueError("Option merges across context boundary, check tokenizer and prompt")
    n = len(whole) - len(left)
    if n > limit:
        raise ValueError("Continuation exceeds model context")
    return whole[-(limit + 1) :], n


def encode_items(items, tok, max_context=2048):
    examples = []
    for i, item in enumerate(items):
        if not 0 <= item.label < len(item.endings) or not all(item.endings):
            raise ValueError(f"missing answer or empty option at row {i}")
        for j, (ctx, tail) in enumerate(zip(item.contexts, item.endings, strict=True)):
            seq, n = tokenize_option(tok, ctx, tail, max_context)
            examples.append((seq, n, i, j))
    return examples


def collate(batch, device):
    """Right pad only. Causality protects all requested logit positions."""
    width = max(len(seq) - 1 for seq, *_ in batch)
    ids = np.zeros((len(batch), width), dtype=np.int64)
    row, col, target = [], [], []
    for b, (seq, n, *_) in enumerate(batch):
        ids[b, : len(seq) - 1] = seq[:-1]
        row.extend([b] * n)
        col.extend(range(len(seq) - n - 1, len(seq) - 1))
        target.extend(seq[-n:])
    return [torch.as_tensor(x, dtype=torch.long, device=device) for x in (ids, row, col, target)]


def selected_logits(model, ids, row, col, **model_args):
    # Skip projections of prompt and padding positions, while retaining the original
    # tied head, final normalization and logit softcap.
    def select(head, args):
        return (args[0][row, col],)

    handle = model.lm_head.register_forward_pre_hook(select)
    try:
        return model(ids, **model_args)
    finally:
        handle.remove()


def log_likelihoods(model, batch):
    device = next(model.parameters()).device
    x, row, col, target = collate(batch, device)
    logits = selected_logits(model, x, row, col)
    scores = -F.cross_entropy(logits.float(), target, reduction="none")
    return scores.new_zeros(x.shape[0]).index_add(0, row, scores)


def batches(examples, max_batch, max_length):
    ordered = sorted(examples, key=lambda item: -len(item[0]))
    cursor = 0
    while cursor < len(ordered):
        size = max(1, min(max_batch, max_length // len(ordered[cursor][0])))
        yield ordered[cursor : cursor + size]
        cursor += size


@torch.inference_mode()
def score(model, tok, items, size=64, token_limit=8192):
    model.eval()
    examples = encode_items(items, tok, model.cfg.max_seq_len)
    scores = [np.full(len(x.endings), np.nan) for x in items]
    for group in batches(examples, size, token_limit):
        out = log_likelihoods(model, group).cpu().tolist()
        for (_, _, i, j), value in zip(group, out, strict=True):
            scores[i][j] = value
    records = []
    for idx, (item, ll) in enumerate(zip(items, scores, strict=True)):
        if not np.isfinite(ll).all():
            raise ValueError(f"non-finite likelihood on example {idx}")
        raw = int(np.argmax(ll))
        norm = int(np.argmax(ll / np.array(list(map(len, item.endings)))))
        records.append(
            {
                "id": idx,
                "gold": item.label,
                "raw": raw,
                "norm": norm,
                "acc": int(raw == item.label),
                "acc_norm": int(norm == item.label),
                "scores": ll.tolist(),
            }
        )
    return records


def task_metrics(task, records):
    n = len(records)
    metrics = {f"{task}/n": n}
    for k in ("acc",) if task == "winogrande" else ("acc", "acc_norm"):
        values = np.asarray([r[k] for r in records])
        metrics[f"{task}/{k}"] = float(values.mean())
        metrics[f"{task}/{k}_se"] = float(values.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return metrics


def split_for(task, suite):
    return "test" if suite == "test" and task in SCIENCE else "validation"


def benchmark(a):
    names = TEST if a.suite == "test" else SCIENCE
    snapshot = development_snapshot(a.source, a.suite) if a.snapshot else None
    model, info = load_model(a.source, device=a.device, completed=snapshot is None)
    if a.device == "cuda":
        model.bfloat16()
    tok = Tokenizer.from_file(str(raw_path("released") / "tokenizer.json"))
    folder = run_dir(a.name or f"{a.source}-{a.suite}")
    splits = {t: split_for(t, a.suite) for t in names}
    files = {t: digest(corpus_file(t, splits[t])) for t in names}
    conf = dict(
        model=info,
        suite=a.suite,
        evaluator=VERSION,
        files=files,
        splits=splits,
        dtype=str(next(model.parameters()).dtype),
        batch_size=a.batch,
        commit=revision(),
        lm_tokenizer=SOURCES["released"]["rev"],
    )
    if snapshot is not None:
        conf.update(snapshot=snapshot)
    logger = Journal(folder, conf, "evaluation", a.wandb, group="choices-" + a.suite)
    result = {}
    try:
        for task in names:
            start = time.perf_counter()
            items = read_items(task, splits[task])
            records = score(model, tok, items, a.batch)
            write_json(folder / (task + ".json"), records)
            stats = task_metrics(task, records)
            stats[f"{task}/seconds"] = time.perf_counter() - start
            result.update(stats)
            logger.log(stats)
        science = float(np.mean([result[f"{task}/{HEADLINE[task]}"] for task in SCIENCE]))
        result["science/score"] = science
        logger.log({"science/score": science})
        write_json(folder / "complete.json", dict(metrics=result, **conf))
    except BaseException:
        logger.close(1)
        raise
    logger.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--name")
    parser.add_argument(
        "--snapshot", action="store_true", help="Evaluate an intermediate checkpoint on development data"
    )
    parser.add_argument("--suite", choices=("dev", "test"), default="dev")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--wandb", choices=("online", "offline", "disabled"), default="online")
    benchmark(parser.parse_args())
