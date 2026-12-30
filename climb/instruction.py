"""Prepare assistant-only math examples. Never use official test examples for fitting."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import xxhash

from climb.fetch import ROOT, digest, paths
from climb.math_eval import chat_prompt, gsm_rows
from climb.prepare import RESERVED, build_guard, normalize, rows, tokenizer
from climb.runtime import revision, write_json
from climb.teacher import render, valid_structure
from sft import _split_gsm8k

BASE = ROOT / "instructions"
CAPS = {"gsm": 8000, "math_aug": 18000, "gsm_aug": 45000, "stories": 8000}
MAX_LEN = 768


def identity(q):
    return xxhash.xxh3_64_intdigest(normalize(q).encode())


def guarded(guard, text):
    return next(guard.iter(" " + normalize(text) + " "), None) is not None


def split_openmath(row):
    """Check agreement with the last literal boxed result."""
    q = row["problem"].strip()
    a = (row.get("expected_answer") or "").strip()
    body, marker, tail = (row.get("generated_solution") or "").rpartition("\\boxed{")
    if not q or not a or len(a) > 84 or not marker or not tail.startswith(a + "}"):
        return None
    if "\\boxed{" in body or chr(96) * 3 in body or len(body) > 1800:
        return None
    body = body.rstrip()
    if body.endswith(("\\[", "$$", "\\(")):
        body = body[:-2].rstrip()
    if body.endswith("$"):
        body = body[:-1].rstrip()
    lines = body.splitlines()
    if lines and re.fullmatch(
        r"(?:therefore,? |thus,? |so,? |hence,? )?(?:the )?(?:final )?(?:answer|result|solution)(?: is)?[: ]*",
        lines[-1].strip(),
        re.I,
    ):
        body = "\n".join(lines[:-1]).strip()
    if not 30 <= len(body) <= 1800 or not q:
        return None
    return q, body, "\\boxed{" + a + "}"


def public_rows():
    for row in gsm_rows("train"):
        split = _split_gsm8k(row["answer"])
        if split:
            yield "gsm", (row["question"].strip(), *split)
    for ex in rows("math_sft"):
        tag = {"augmented_math": "math_aug", "augmented_gsm8k": "gsm_aug"}.get(ex["problem_source"])
        if tag:
            yield tag, split_openmath(ex)


def synthetic_rows(path, count=8):
    raw = [json.loads(line) for line in path.read_text().splitlines()]
    if len(set(r["id"] for r in raw)) != len(raw):
        raise ValueError("repeated synthesis ID")
    for r in sorted(raw, key=lambda x: x["id"]):
        if r["status"] != "accepted" or not valid_structure(r):
            continue
        for i in range(count):
            q, rationale, answer = render(r, f"train-{r['id']}-{i}")
            yield "stories", (q, rationale, "\\boxed{" + str(answer) + "}")


def encode_chat(tok, q, reasoning, final, *, effort=None):
    if effort is None:
        effort = "low" if identity(q) % 4 == 0 and len(reasoning) < 400 else "medium"
    if effort not in ("low", "medium"):
        raise ValueError("unsupported effort")
    prefix = chat_prompt(q, effort)
    completion = (
        "<think>\n" + reasoning.strip() + "\n</think>\n\n" + final.strip() + "<|end|>\n<|endoftext|>"
    )
    prompt_ids = tok.encode(prefix, add_special_tokens=False).ids
    full = tok.encode(prefix + completion, add_special_tokens=False).ids
    if full[: len(prompt_ids)] != prompt_ids:
        raise ValueError("chat boundary merges into assistant output")
    return full, len(prompt_ids)


class Writer:
    def __init__(self, name, *, directory=None):
        self.name = name
        self.path = (BASE if directory is None else directory) / name
        self.path.mkdir(parents=True, exist_ok=True)
        self.offsets = [0]
        self.prompts = []
        self.f = (self.path / "tokens.partial").open("wb")
        self.stats = Counter()

    def add(self, full, start):
        if not 0 < start < len(full) <= MAX_LEN:
            raise ValueError("bad assistant-only span")
        self.f.write(np.asarray(full, dtype="<u2").tobytes())
        self.prompts.append(start)
        self.offsets.append(self.offsets[-1] + len(full))

    def finish(self, source_hashes):
        self.f.close()
        if not self.prompts:
            raise ValueError(f"empty source {self.name}")
        (self.path / "tokens.partial").replace(self.path / "tokens.u16")
        np.asarray(self.offsets, dtype="<u8").tofile(self.path / "offsets.u64")
        np.asarray(self.prompts, dtype="<u2").tofile(self.path / "prompts.u16")
        record = dict(
            name=self.name,
            records=len(self.prompts),
            tokens=self.offsets[-1],
            labels=self.offsets[-1] - sum(self.prompts),
            dropped=dict(self.stats),
            digests={k: digest(self.path / k) for k in ("tokens.u16", "offsets.u64", "prompts.u16")},
            sources=source_hashes,
            commit=revision(),
        )
        write_json(self.path / "manifest.json", record)
        print(
            self.name, record["records"], record["tokens"], record["labels"], record["dropped"], flush=True
        )


class Corpus:
    def __init__(self, name, *, directory=None):
        folder = (BASE if directory is None else directory) / name
        self.name = name
        self.meta = json.loads((folder / "manifest.json").read_text())
        for file, sha in self.meta["digests"].items():
            if digest(folder / file) != sha:
                raise ValueError("instruction digest mismatch")
        self.raw = np.memmap(folder / "tokens.u16", mode="r", dtype="<u2")
        self.offsets = np.fromfile(folder / "offsets.u64", dtype="<u8")
        self.prompts = np.fromfile(folder / "prompts.u16", dtype="<u2")
        self.lengths = np.diff(self.offsets)
        if not (
            len(self.lengths) == len(self.prompts) == self.meta["records"]
            and self.offsets[-1] == len(self.raw)
            and (self.prompts < self.lengths).all()
        ):
            raise ValueError("instruction index invalid")

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, index):
        start, stop = self.offsets[index : index + 2]
        return self.raw[int(start) : int(stop)], int(self.prompts[index])


def create(stories=None):
    tok = tokenizer()
    guard = build_guard()
    # The original train split may contain duplicate questions. Block all dev questions by text.
    dev = {identity(row["question"]) for row in gsm_rows("dev")}
    seen = set()
    if stories:
        sources = {"wording": digest(stories)}
        data = synthetic_rows(stories)
        names = ["stories"]
        prior = set()
    else:
        sources = {k: [digest(p) for p in paths(k)] for k in ("gsm8k", "openmath2", "math_sft")}
        data = public_rows()
        names = ["gsm", "math_aug", "gsm_aug"]
        # Omit augmented prompts from the entire OpenMath shard used to construct C.
        prior = {
            identity(q)
            for q in pq.read_table(paths("openmath2")[0], columns=["problem"]).column(0).to_pylist()
        }
    writers = {k: Writer(k) for k in names}
    for name, ex in data:
        w = writers[name]
        if len(w.prompts) >= CAPS[name]:
            continue
        if ex is None:
            w.stats["solution_format"] += 1
            continue
        q, rationale, answer = ex
        key = identity(q)
        if key in seen:
            w.stats["duplicate"] += 1
            continue
        if key in dev or (name.endswith("_aug") and key in prior):
            w.stats["dev_or_pretrain_question"] += 1
            continue
        raw = q + "\n" + rationale + "\n" + answer
        if not rationale or any(tag in raw for tag in (*RESERVED, "<think>", "</think>")):
            w.stats["format"] += 1
            continue
        if guarded(guard, raw):
            w.stats["protected_overlap"] += 1
            continue
        full, start = encode_chat(tok, q, rationale, answer)
        if not start + 8 <= len(full) <= MAX_LEN:
            w.stats["length"] += 1
            continue
        seen.add(key)
        w.add(full, start)
    for w in writers.values():
        w.finish(sources)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stories", type=Path, help="Use a vetted teacher JSONL to make only the stories pool."
    )
    create(parser.parse_args().stories)
