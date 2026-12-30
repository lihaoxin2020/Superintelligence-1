"""Additional supervised math pools with source-level and numeric agreement checks."""
import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import re

from climb.fetch import SOURCES, digest, fetch, paths
from climb.instruction import MAX_LEN, Writer, encode_chat, guarded, identity, split_openmath
from climb.math_eval import gsm_rows
from climb.math_proxy import items, shape, table
from climb.prepare import RESERVED, build_guard, rows, tokenizer
from grpo import _normalize_answer, extract_answer

EXTRA = json.loads(Path(__file__).with_name("math_sources.json").read_text())
NUM = r"[0-9]{1,7}(?:\.[0-9]{1,5})?"
BINARY = re.compile(rf"(?<![\w.+*/=^,-])({NUM}) *([+*/-]) *({NUM}) *= *(-?{NUM})(?!\w|[.,]\d|%)")


def easy_checks(text):
    """A conservative diagnostic for unambiguous, two-operand equations.

    Skip composite expressions, units, rounding and obvious percentage cases.
    This does not certify the rationale or its relationship to the question.
    """
    src = text.replace("×", "*").replace("÷", "/").replace("−", "-")
    src = re.sub(r"(?<=\d),(?=\d{3}\b)", "", src)
    checks = errors = 0
    for match in BINARY.finditer(src):
        left = src[: match.start()].rstrip()
        right = src[match.end() :].lstrip()
        if left.endswith(tuple("+-*/^=(%")) or right.startswith(tuple("+-*/^=)%")):
            continue
        x, op, y, z = match.groups()
        a, b, target = Fraction(x), Fraction(y), Fraction(z)
        if op == "/" and b == 0:
            checks += 1
            errors += 1
            continue
        value = {"+": a + b, "-": a - b, "*": a * b, "/": a / b if b else None}[op]
        if op == "/" and value.denominator > 1:
            # Avoid flagging rounded results in word problems.
            continue
        checks += 1
        errors += int(value != target)
    return checks, errors


def number_list(q):
    return sorted(re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d{3}\b)", "", q)))


def meta_solution(row, truth):
    if row["type"] != "GSM_Rephrased":
        return None
    orig = row["original_question"].strip()
    expected = truth.get(identity(orig))
    if not expected:
        return None
    question = row["query"].strip()
    if number_list(question) != number_list(orig) or shape(orig) == shape(question):
        return None
    raw, marker, answer = row["response"].rpartition("The answer is:")
    if not marker or _normalize_answer(answer) != expected or extract_answer(raw) != expected:
        return None
    body = raw.rpartition("####")[0].strip()
    body = re.sub(r"<<[^>]*>>", "", body).strip()
    if not body or "\\boxed{" in body or not re.fullmatch(r"-?\d+(?:\.\d+)?", expected):
        return None
    return question, body, "\\boxed{" + expected + "}"


def acceptable(ex, guard):
    q, reason, answer = ex
    text = q + "\n" + reason + "\n" + answer
    if any(t in text for t in (*RESERVED, "<think>", "</think>", "####")):
        return "special"
    if not (12 <= len(q.split()) <= 160 and 30 <= len(reason) <= 1500):
        return "length"
    if guarded(guard, text):
        return "protected_overlap"
    if easy_checks(reason)[1]:
        return "equation"
    return None


def add(writer, tok, example):
    ids, start = encode_chat(tok, *example)
    if not start + 8 <= len(ids) <= MAX_LEN:
        writer.stats["token_limit"] += 1
        return False
    writer.add(ids, start)
    return True


def make_meta(tok, guard, blocked, sources):
    training = {identity(row["question"]): extract_answer(row["answer"]) for row in gsm_rows("train")}
    valid = Counter()
    writer = Writer("rephrased")
    with paths("meta_math")[0].open() as stream:
        data = json.load(stream)
    for row in data:
        if row["type"] != "GSM_Rephrased":
            continue
        ex = meta_solution(row, training)
        if ex is None:
            writer.stats["origin_or_answer"] += 1
            continue
        key = identity(row["original_question"])
        pattern = shape(ex[0])
        if pattern in blocked or valid[key] >= 4:
            writer.stats["duplicate_or_cap"] += 1
            continue
        reason = acceptable(ex, guard)
        if reason:
            writer.stats[reason] += 1
            continue
        if add(writer, tok, ex):
            blocked.add(pattern)
            valid[key] += 1
    writer.finish(sources)
    print("unique parent questions", len(valid), flush=True)


def make_openmath(tok, guard, blocked, sources):
    # Seek at least two distinct solution texts from separate rows with the same
    # literal question and canonical integer answer. They may share a generator.
    by_question = {}
    conflicts = set()
    filtered = Counter()
    for row in rows("extra_math"):
        if row["problem_source"] != "augmented_gsm8k":
            continue
        ex = split_openmath(row)
        if not ex:
            filtered["format"] += 1
            continue
        q, body, answer = ex
        ident = identity(q)
        pattern = shape(q)
        if pattern in blocked:
            filtered["blocked"] += 1
            continue
        norm = _normalize_answer(row["expected_answer"])
        if not norm or not re.fullmatch(r"\d{1,6}", norm):
            filtered["numeric"] += 1
            continue
        reason = acceptable(ex, guard)
        if reason:
            filtered[reason] += 1
            continue
        if ident not in by_question:
            by_question[ident] = [q, norm, body, {identity(body)}]
        else:
            _, prior, shortest, solutions = by_question[ident]
            if prior != norm:
                conflicts.add(ident)
            solutions.add(identity(body))
            if len(body) < len(shortest):
                by_question[ident][2] = body
    print("filter counts", dict(filtered), "conflicting labels", len(conflicts), flush=True)
    for name, agreement in [("agreed", True), ("supplement", False)]:
        writer = Writer(name)
        writer.stats.update(filtered)
        for ident, (q, norm, body, solutions) in by_question.items():
            if (len(solutions) > 1) != agreement:
                continue
            if ident in conflicts or shape(q) in blocked:
                writer.stats["conflict_or_variant"] += 1
                continue
            if add(writer, tok, (q, body, "\\boxed{" + norm + "}")):
                blocked.add(shape(q))
        writer.finish(sources)


def create(download=False):
    SOURCES.update(EXTRA)
    for key, spec in EXTRA.items():
        if download:
            for name in spec["files"]:
                fetch(key, name)
        if [digest(path) for path in paths(key)] != spec["hashes"]:
            raise ValueError(f"{key} source mismatch")
    sources = {k: [digest(p) for p in paths(k)] for k in ("gsm8k", "openmath2", "math_sft", *EXTRA)}
    # Block every original question in the pilot OpenMath and supervised shards,
    # all original GSM8K prompts, dev and test included, plus all proxy shapes.
    blocked = {
        shape(q)
        for k, key in [("gsm8k", "question"), ("openmath2", "problem"), ("math_sft", "problem")]
        for q in table(k, key)
    }
    blocked.update(shape(q) for q, _ in items())
    print("blocked patterns", len(blocked), flush=True)
    tok, guard = tokenizer(), build_guard()
    make_meta(tok, guard, blocked, sources)
    make_openmath(tok, guard, blocked, sources)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fetch", action="store_true")
    create(ap.parse_args().fetch)
