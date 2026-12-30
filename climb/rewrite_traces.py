"""Pair the prepared MetaMath rewrites with checked annotations from their original training questions."""

from collections import Counter
import json

import numpy as np

from climb.equations import equations
from climb.fetch import SOURCES, digest, paths
from climb.instruction import Corpus, Writer, encode_chat, guarded, identity
from climb.math_eval import chat_prompt, gsm_rows
from climb.math_extra import EXTRA, meta_solution, number_list
from climb.prepare import build_guard, normalize, tokenizer
from grpo import extract_answer


def checked_trace(parent, rewritten, final):
    if number_list(parent["question"]) != number_list(rewritten):
        return None
    if not extract_answer(final) or extract_answer(parent["answer"]) != extract_answer(final):
        return None
    return equations(parent["answer"])


def shorter(tok, original, n, example, trace):
    """Keep the exact existing effort marker and prompt, irrespective of answer length."""
    question, reasoning, final = example
    effort = "low" if identity(question) % 4 == 0 and len(reasoning) < 400 else "medium"
    text = (
        chat_prompt(question, effort)
        + "<think>\n"
        + trace
        + "\n</think>\n\n"
        + final
        + "<|end|>\n<|endoftext|>"
    )
    ids = tok.encode(text, add_special_tokens=False).ids
    if not np.array_equal(ids[:n], original[:n]):
        raise ValueError("question or effort changed")
    return ids if len(ids) < len(original) else original


def originals(pool, tok):
    """Match each prior sequence byte for byte, using the raw rewrite order and its stated source."""
    parents = {normalize(r["question"]): r for r in gsm_rows("train")}
    truth = {identity(key): extract_answer(row["answer"]) for key, row in parents.items()}
    i = 0
    with paths("meta_math")[0].open() as stream:
        rows = json.load(stream)
    for row in rows:
        if row["type"] != "GSM_Rephrased":
            continue
        example = meta_solution(row, truth)
        if example is None:
            continue
        matched, n = pool[i]
        ids, start = encode_chat(tok, *example)
        if n != start or len(matched) != len(ids) or not np.array_equal(ids, matched):
            continue
        yield parents[normalize(row["original_question"])], example, matched, n
        i += 1
        if i == len(pool):
            return
    raise ValueError(f"reconstructed only {i} of {len(pool)} questions")


def create():
    SOURCES.update(EXTRA)
    tok, guard = tokenizer(), build_guard()
    original = Corpus("rephrased")
    sources = {k: [digest(p) for p in paths(k)] for k in ("gsm8k", "meta_math")}
    if any(sources[k] != original.meta["sources"][k] for k in sources):
        raise ValueError("changed raw source")
    output = Writer("rephrased_equations")
    counts = Counter()
    for parent, example, ids, n in originals(original, tok):
        question, _, final = example
        trace = checked_trace(parent, question, final)
        if not trace:
            counts["unverified"] += 1
        elif guarded(guard, question + "\n" + trace + "\n" + final):
            counts["overlap"] += 1
        else:
            new = shorter(tok, ids, n, example, trace)
            counts["shortened" if len(new) < len(ids) else "unchanged"] += 1
            ids = new
        output.add(ids, n)
    if sum(counts.values()) != len(original) or not counts["shortened"]:
        raise ValueError("unexpected number of eligible rewrites")
    output.finish(dict(**sources, parent=original.meta["digests"], counts=dict(counts)))
    dest = Corpus(output.name)
    if dest.meta["digests"]["prompts.u16"] != original.meta["digests"]["prompts.u16"]:
        raise ValueError("changed prompt lengths")
    for i in range(len(original)):
        left, n = original[i]
        right, m = dest[i]
        if n != m or len(right) > len(left) or not np.array_equal(left[:n], right[:m]):
            raise ValueError("prompt mismatch")
    print("checked prompts", len(original), counts, flush=True)


if __name__ == "__main__":
    create()
