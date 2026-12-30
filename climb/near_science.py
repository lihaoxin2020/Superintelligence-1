"""Compare retained science prompts with protected questions and supporting passages."""

import argparse
from collections import Counter

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from climb.adapt_data import get_sources
from climb.cache_science import DEFAULT
from climb.choices import SCIENCE, corpus_file
from climb.fetch import ROOT, digest, raw_path
from climb.near_math import Index, words
from climb.runtime import write_json
from climb.verify import ensure, read

RECEIPT = ROOT / "audit" / "near-science.json"
SPLITS = ("validation", "test")
FIELDS = ("question", "support")


def split_prompt(text):
    prompt, end, suffix = text.rpartition("\nAnswer:")
    support, sep, question = prompt.rpartition("Question: ")
    ensure(end and sep and not suffix.strip() and question.strip(), "unexpected prompt structure")
    return dict(question=question.strip(), support=support.strip())


def heldout(tok):
    indexes = {k: Index() for k in FIELDS}
    results = {}
    for split in SPLITS:
        results[split] = {}
        for task in SCIENCE:
            file = corpus_file(task, split)
            columns = ["question", "support"] if task == "sciq" else ["question"]
            data = pq.read_table(file, columns=columns).to_pylist()
            results[split][task] = dict(
                file=digest(file), n=len(data), question=[], support=[], excluded=[]
            )
            for i, row in enumerate(data):
                prefix = row["support"].lstrip() + "\n" if task == "sciq" else ""
                text = prefix + "Question: " + row["question"] + "\nAnswer:"
                context = tok.encode(text, add_special_tokens=False).ids
                parts = split_prompt(tok.decode(context, skip_special_tokens=False))
                for field, value in parts.items():
                    if words(value):
                        indexes[field].add((split, task, i), value)
    return indexes, results


def unpack(data, tok):
    for q in data:
        prefixes = [ids[:-length] for ids, length in q.pairs]
        ensure(prefixes and all(v == prefixes[0] for v in prefixes), "different option prefixes")
        yield split_prompt(tok.decode(prefixes[0], skip_special_tokens=False))


def scan(indexes, parts):
    for field, text in parts.items():
        if words(text):
            for key, mode in indexes[field].match(text).items():
                yield key, field, mode


def build(*, fresh=False):
    sources, _ = get_sources("science", DEFAULT, use_cache=not fresh)
    tok_file = raw_path("released") / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_file))
    indexes, results = heldout(tok)
    stats = Counter()
    data = {}
    for key, corpus in sources.items():
        data[key] = corpus.meta
        for parts in unpack(corpus, tok):
            for (split, task, index), field, mode in scan(indexes, parts):
                results[split][task][field].append(index)
                stats["/".join((split, task, key, field, mode))] += 1
    ensure(sum(v["records"] for v in data.values()) == 27183, "unexpected science data")
    for split, tasks in results.items():
        for task, meta in tasks.items():
            for field in FIELDS:
                meta[field] = sorted(set(meta[field]))
            meta["excluded"] = sorted(set(meta["question"]) | set(meta["support"]))
            print(split, task, meta["n"], *(len(meta[k]) for k in [*FIELDS, "excluded"]))
    print("pairs", sum(stats.values()))
    return dict(tokenizer=digest(tok_file), pools=data, splits=results, pairs=dict(sorted(stats.items())))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", action="store_true", help="independently regenerate the training prompts")
    args = ap.parse_args()
    report = build(fresh=args.verify)
    if args.verify or RECEIPT.exists():
        ensure(report == read(RECEIPT), "changed science overlap audit")
    else:
        write_json(RECEIPT, report)
    print("science receipt", digest(RECEIPT))


if __name__ == "__main__":
    main()
