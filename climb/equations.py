"""Short arithmetic supervision on the same prompts as the GSM8K training pool."""

import ast
from fractions import Fraction
import operator
import re

import numpy as np

from climb.fetch import digest
from climb.instruction import Corpus, Writer, encode_chat, guarded, identity
from climb.math_eval import chat_prompt, gsm_path, gsm_rows
from climb.prepare import build_guard, tokenizer
from sft import _split_gsm8k

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def number(expr):
    """Evaluate a short annotation as a rational using decimal text and four operators."""
    if not re.fullmatch(r"[0-9.+*/() -]{1,100}", expr):
        raise ValueError("bad annotation")

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Fraction(ast.get_source_segment(expr, node))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -visit(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](visit(node.left), visit(node.right))
        raise ValueError("unsupported operation")

    return visit(ast.parse(expr, mode="eval").body)


def equations(answer):
    """Require every calculation to check exactly, including agreement on the final result."""
    body, sep, final = answer.partition("####")
    traces = re.findall(r"<<([^<>]+)>>", body)
    if not sep or not traces or len(traces) != body.count("<<") or len(traces) != body.count(">>"):
        return None
    lines = []
    for trace in traces:
        lhs, equal, rhs = trace.strip().partition("=")
        lhs = lhs.replace(" ", "").replace("×", "*").replace("÷", "/")
        rhs = rhs.strip()
        if not equal or not re.fullmatch(r"-?\d+(?:\.\d+)?", rhs):
            return None
        try:
            if number(lhs) != Fraction(rhs):
                return None
        except (ValueError, SyntaxError, ZeroDivisionError):
            return None
        lines.append(lhs + " = " + rhs)
    final = final.strip().replace(",", "")
    if not re.fullmatch(r"-?\d+(?:\.\d+)?", final) or Fraction(rhs) != Fraction(final):
        return None
    return "\n".join(lines)


def create():
    tok = tokenizer()
    guard = build_guard()
    parent = Corpus("gsm")
    source = gsm_rows("train")
    if len(parent) != len(source):
        raise ValueError("expected exactly the original retained GSM8K rows")
    writer = Writer("equations")
    shorter = 0
    for i, row in enumerate(source):
        q = row["question"].strip()
        reasoning, final = _split_gsm8k(row["answer"])
        ref, split = parent[i]
        expected, start = encode_chat(tok, q, reasoning, final)
        if start != split or not np.array_equal(expected, ref):
            raise ValueError("source pool does not match the original questions in order")
        compact = equations(row["answer"])
        if compact and not guarded(guard, q + "\n" + compact + "\n" + final):
            # Keep effort, prompt and final answer identical to those of this parent record.
            effort = "low" if identity(q) % 4 == 0 and len(reasoning) < 400 else "medium"
            text = (
                chat_prompt(q, effort)
                + "<think>\n"
                + compact
                + "\n</think>\n\n"
                + final.strip()
                + "<|end|>\n<|endoftext|>"
            )
            seq = tok.encode(text, add_special_tokens=False).ids
            if seq[:start] != expected[:start]:
                raise ValueError("prompt changed")
            if len(seq) < len(ref):
                ref = seq
                shorter += 1
        writer.add(ref, split)
    if shorter == 0:
        raise ValueError("no valid traces")
    writer.finish(dict(gsm8k=digest(gsm_path("train")), parent=parent.meta["digests"], shortened=shorter))
    print("shortened", shorter, "unchanged", len(parent) - shorter, "original tokens", len(parent.raw))


if __name__ == "__main__":
    create()
