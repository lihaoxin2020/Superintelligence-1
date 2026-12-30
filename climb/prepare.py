"""Produce deduplicated document pools and fixed held-out text. No model calls."""
import argparse
import concurrent.futures as cf
import gzip
import itertools
import json
import os
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

import ahocorasick
import numpy as np
import pyarrow.parquet as pq
import xxhash
from tokenizers import Tokenizer

from climb.fetch import ROOT, digest, paths, raw_path
from climb.fetch import SOURCES as LOCK
from data import SOURCES, _extract

EOS = 32000
DATA = ROOT / "corpus"
HELD = {"fineweb_edu": 512, "finemath": 384, "stackv2_edu": 512}
# Upper bounds for the offline pools in millions. Mixing stops at the exact budget.
POOL = {
    "fineweb_edu": 178,
    "fineweb_extra": 60,
    "finemath": 75,
    "stackv2_edu": 68,
    "cosmopedia": 69,
    "arxiv": 145,
    "pes2o": 95,
    "algebraic": 29,
    "code_reasoning": 65,
    "nemotron_math": 45,
    "nemotron_code": 55,
    "nemotron_science": 30,
    "wiki": 49,
    "stackexchange": 25,
    "openwebmath": 60,
    "natural_reasoning": 20,
    "fineweb_dedup": 210,
    "finemath4": 150,
    "cosmo2": 90,
    "openmath2": 24,
    "procedural": 26,
}
RESERVED = ("<|endoftext|>", "<|system|>", "<|assistant|>", "<|user|>", "<|end|>")


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def source_spec(key):
    if key == "procedural":
        from climb.exercises import SEED

        return {
            "generator": "climb.exercises",
            "seed": SEED,
            "sha256": digest(Path(__file__).with_name("exercises.py")),
        }
    if key == "fineweb_extra":
        src = LOCK["fineweb_edu"]
        return {**src, "files": src["files"][1:]}
    return LOCK[key]


def rows(key):
    if key == "procedural":
        from climb.exercises import exercises

        yield from exercises()
        return
    if key == "fineweb_extra":
        files = paths("fineweb_edu")[1:]
        key = "fineweb_edu"
    else:
        files = paths(key)
    for path in files:
        if path.suffix == ".parquet":
            cols = None
            if key in SOURCES:
                cols = list(SOURCES[key].text_keys)
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=128, columns=cols, use_threads=False):
                yield from batch.to_pylist()
        else:
            # A bounded byte range can end in an incomplete JSON line / gzip member.
            partial = bool(LOCK[key].get("max_mib"))
            try:
                with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as f:
                    for line in f:
                        if line.strip() and (line.endswith(b"\n") or not partial):
                            yield json.loads(line)
            except EOFError:
                if not partial:
                    raise


def curated_reject(name, item, questions):
    """Return a rejection reason for the curated arm, or None."""
    if name == "cosmo2" and not item["format"].startswith("textbook"):
        return "not_textbook"
    if name == "openmath2":
        if item["problem_source"] not in ("augmented_math", "augmented_gsm8k"):
            return "not_augmented"
        answer = (item["expected_answer"] or "").strip()
        last = item["generated_solution"].rpartition("\\boxed{")
        if not answer or not last[1] or not last[2].startswith(answer + "}"):
            return "unmatched_answer"
        question = normalize(item["problem"])
        if question in questions:
            return "repeated_question"
        questions.add(question)
    return None


def text_of(key, row):
    if key == "openmath2":
        return _extract(row, ("problem", "generated_solution"))
    return _extract(row, SOURCES[key].text_keys if key in SOURCES else ("text",))


def protected():
    """Screen held-out prompts; preserve official test sets exclusively for evaluation."""
    for key, field in [
        ("gsm8k", "question"),
        ("math", "problem"),
        ("arc", "question"),
        ("sciq", "question"),
        ("hellaswag", "ctx"),
        ("winogrande", "sentence"),
    ]:
        for path in paths(key):
            if not path.name.startswith(("test-", "validation-")):
                continue
            yield from pq.read_table(path, columns=[field]).column(0).to_pylist()
    for ex in rows("wikitext"):
        yield ex["text"]
    for key, n in HELD.items():
        for ex in itertools.islice(rows(key), n):
            yield text_of(key, ex)


def build_guard():
    guard = ahocorasick.Automaton()
    for text in protected():
        words = normalize(text).split()
        if 0 < len(words) <= 13:
            if len(" ".join(words)) >= 24:
                guard.add_word(" " + " ".join(words) + " ", True)
        else:
            # Nonoverlapping anchors, including the final 13 words, control RAM.
            for i in range(0, len(words) - 12, 13):
                guard.add_word(" " + " ".join(words[i : i + 13]) + " ", True)
            if len(words) > 13:
                guard.add_word(" " + " ".join(words[-13:]) + " ", True)
    guard.make_automaton()
    return guard


def tokenizer():
    tok = Tokenizer.from_file(str(raw_path("phi") / "tokenizer.json"))
    published = Tokenizer.from_file(str(raw_path("released") / "tokenizer.json"))
    assert tok.get_vocab() == published.get_vocab()
    assert tok.token_to_id("<|endoftext|>") == EOS
    return tok


def validation(tok):
    (DATA / "dev").mkdir(parents=True, exist_ok=True)
    for name in ("wikitext", *HELD):
        tokens = []
        examples = rows(name)
        if name == "wikitext":
            # Reassemble paragraphs of each validation article. Headings separate articles.
            joined = "\n".join(row["text"].strip() for row in examples)
            texts = re.split(r"(?m)(?=^= [^=].*? =\s*$)", joined)
        else:
            texts = (text_of(name, row) for row in itertools.islice(examples, HELD[name]))
        for text in texts:
            if text.strip():
                tokens.extend(tok.encode(text.strip(), add_special_tokens=False).ids)
                tokens.append(EOS)
            if len(tokens) >= 262145:
                break
        out = DATA / "dev" / (name + ".u16")
        temp = out.with_suffix(".partial")
        np.asarray(tokens[:262145], dtype="<u2").tofile(temp)
        if out.exists() and digest(out) != digest(temp):
            raise ValueError(f"Refusing to replace a different validation stream: {out}")
        temp.replace(out)
        print("dev", name, out.stat().st_size // 2, digest(out), flush=True)


def build_pool(item):
    name, cap = item
    dest = DATA / "pools" / name
    dest.mkdir(parents=True, exist_ok=True)
    spec = dict(source=source_spec(name), cap=cap, guard=GUARD_VERSION)
    done = dest / "manifest.json"
    if done.exists() and json.loads(done.read_text())["spec"] == spec:
        print("reusing", name, flush=True)
        return
    tok = tokenizer()
    start = time.perf_counter()
    kept = 0
    stats = Counter()
    seen = set()
    questions = set()
    offsets, hashes = [0], []
    source = itertools.islice(rows(name), HELD.get(name, 0), None)
    with (dest / "ids.u16.partial").open("wb") as out:
        for items in itertools.batched(source, 48):
            texts = []
            ids = []
            for item in items:
                reason = curated_reject(name, item, questions)
                if reason:
                    stats[reason] += 1
                    continue
                text = text_of(name, item)
                norm = " " + normalize(text) + " "
                signature = xxhash.xxh3_64_intdigest(norm.encode())
                if not text or any(word in text for word in RESERVED):
                    stats["empty_or_reserved"] += 1
                elif signature in seen:
                    stats["duplicate"] += 1
                elif next(GUARD.iter(norm), None) is not None:
                    stats["protected_overlap"] += 1
                else:
                    seen.add(signature)
                    texts.append(text)
                    ids.append(signature)
            for enc, sid in zip(tok.encode_batch(texts, add_special_tokens=False), ids):
                toks = enc.ids
                if not toks or any(t >= EOS for t in toks):
                    stats["special_id"] += 1
                    continue
                if name == "openmath2" and not (48 <= len(toks) <= 640):
                    stats["length"] += 1
                    continue
                toks.append(EOS)
                out.write(np.asarray(toks, dtype="<u2").tobytes())
                kept += len(toks)
                offsets.append(kept)
                hashes.append(sid)
            if kept >= cap * 1_000_000:
                break
    if not kept:
        raise ValueError(f"No usable rows for {name}")
    (dest / "ids.u16.partial").replace(dest / "ids.u16")
    np.asarray(offsets, dtype="<u8").tofile(dest / "offsets.u64")
    np.asarray(hashes, dtype="<u8").tofile(dest / "hash.u64")
    meta = dict(
        spec=spec, tokens=kept, documents=len(hashes), dropped=dict(stats), sha256=digest(dest / "ids.u16")
    )
    done.write_text(json.dumps(meta, indent=2) + "\n")
    print(name, kept, len(hashes), stats, round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    import multiprocessing as mp

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    tok = tokenizer()
    validation(tok)
    GUARD_VERSION = digest(Path(__file__)) + digest(Path(__file__).with_name("sources.json"))
    GUARD = build_guard()
    print("anchor count", len(GUARD), flush=True)
    with cf.ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        todo = [pool.submit(build_pool, (key, POOL[key])) for key in args.names or POOL]
        for res in cf.as_completed(todo):
            res.result()
