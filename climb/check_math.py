"""Check the actual assistant-training tokens for development and test prompts."""

import ahocorasick

from climb.audit import exact_hits
from climb.fetch import ROOT, digest
from climb.instruction import BASE, Corpus
from climb.math_eval import questions
from climb.math_proxy import PROXY
from climb.prepare import tokenizer
from climb.runtime import write_json


def targets(tok):
    idx = ahocorasick.Automaton()
    width = 0
    for task in ("gsm8k-dev", "openmath-proxy", "gsm8k", "math500"):
        for i, (q, _) in enumerate(questions(task)):
            ids = tok.encode(q.strip(), add_special_tokens=False).ids
            # Search both the bare encoding and the end of the prompt after the
            # first token, since the tokenizer can merge with a preceding line break.
            for seq in (ids, ids[1:]):
                if len(seq) < 8:
                    continue
                width = max(width, len(seq))
                key = "".join(map(chr, seq))
                idx.add_word(key, idx.get(key, []) + [(task, i)])
    idx.make_automaton()
    return idx, width


def check():
    tok = tokenizer()
    query = targets(tok)
    pools = {}
    for folder in sorted(BASE.iterdir()):
        if not (folder / "manifest.json").exists():
            continue
        data = Corpus(folder.name)
        hits = exact_hits(data.raw, *query)
        pools[folder.name] = dict(
            records=len(data), tokens=len(data.raw), hits=hits, sha256=data.meta["digests"]["tokens.u16"]
        )
        print(folder.name, len(data), len(data.raw), len(hits), flush=True)
    if not pools:
        raise ValueError("no training pools found")
    receipt = ROOT / "audit" / "math-supervision.json"
    write_json(receipt, dict(proxy=digest(PROXY), pools=pools))
    if any(p["hits"] for p in pools.values()):
        raise ValueError("question overlap in math instruction data")
    print("verified", sum(p["records"] for p in pools.values()), "math examples", flush=True)


if __name__ == "__main__":
    check()
