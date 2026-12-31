"""Scan the user part of math instruction prompts for near copies of protected questions."""
import argparse
from collections import Counter, defaultdict
import re

import numpy as np

from climb.checkpoint import run_dir
from climb.fetch import ROOT, digest
from climb.instruction import BASE, Corpus
from climb.math_eval import SUFFIX, chat_prompt, questions
from climb.paired import paired_accuracy
from climb.prepare import normalize, tokenizer
from climb.runtime import write_json
from climb.verify import ensure, read

TASKS = ("gsm8k-dev", "openmath-proxy", "gsm8k", "math500")
RECEIPT = ROOT / "audit" / "near-math.json"


def user_text(tok, ids):
    """Tokenizer decoding can turn the newline after a special token into a space."""
    text = tok.decode(ids, skip_special_tokens=False)
    prefix, sep, rest = text.partition("<|user|>")
    user, tail, end = rest.rpartition(SUFFIX)
    ensure(
        sep
        and tail
        and "<|system|>" in prefix
        and end.rstrip().endswith("<|assistant|>")
        and not end.replace("<|assistant|>", "").replace("<|end|>", "").strip()
        and "<|user|>" not in user
        and user.strip(),
        "unexpected chat wrapper",
    )
    return normalize(user)


def words(text):
    return tuple(re.findall(r"\w+|#", re.sub(r"\d+(?:[.,]\d+)*", " # ", normalize(text).replace("#", " "))))


def triples(sequence):
    return set(zip(sequence, sequence[1:], sequence[2:]))


class Index:
    def __init__(self):
        self.sizes = {}
        self.postings = defaultdict(list)
        self.exact = defaultdict(list)
        self.literal = defaultdict(list)

    def add(self, item, text):
        ensure(item not in self.sizes, "repeated item")
        sequence = words(text)
        items = triples(sequence)
        self.sizes[item] = len(items)
        self.literal[normalize(text)].append(item)
        if sequence:
            self.exact[sequence].append(item)
        if len(items) >= 10:
            for t in items:
                self.postings[t].append(item)

    def match(self, text):
        sequence = words(text)
        items = triples(sequence)
        hits = {}
        if len(items) >= 10:
            common = Counter(i for t in items for i in self.postings.get(t, ()))
            for item, intersection in common.items():
                # Exact Jaccard threshold of 1/2, including the boundary.
                if 3 * intersection >= self.sizes[item] + len(items):
                    hits[item] = "trigrams"
        hits.update((i, "template") for i in self.exact.get(sequence, ()))
        hits.update((i, "literal") for i in self.literal.get(normalize(text), ()))
        return hits


def protected(tok):
    index = Index()
    totals = {}
    for task in TASKS:
        items = questions(task)
        totals[task] = len(items)
        for i, (question, _) in enumerate(items):
            ids = tok.encode(chat_prompt(question), add_special_tokens=False).ids
            index.add((task, i), user_text(tok, ids))
    return index, totals


def summary(index, prompts):
    kinds = {k: defaultdict(set) for k in ("literal", "template", "trigrams")}
    records = matched = 0
    for p in prompts:
        records += 1
        result = index.match(p)
        matched += int(bool(result))
        for (task, i), kind in result.items():
            kinds[kind][task].add(i)
    return dict(
        records=records,
        matched=matched,
        hits={k: {t: sorted(v) for t, v in value.items()} for k, value in kinds.items()},
    )


def build():
    tok = tokenizer()
    index, totals = protected(tok)
    pools = {}
    hits = {key: set() for key in TASKS}
    for folder in sorted(BASE.iterdir()):
        if not (folder / "manifest.json").exists():
            continue
        data = Corpus(folder.name)
        stats = summary(
            index, (user_text(tok, x[:start].tolist()) for x, start in (data[i] for i in range(len(data))))
        )
        ensure(stats["records"] == len(data), "missing input")
        pools[folder.name] = dict(**stats, sha256=data.meta["digests"]["tokens.u16"])
        for section in stats["hits"].values():
            for t, items in section.items():
                hits[t].update(items)
        print(
            folder.name,
            len(data),
            stats["matched"],
            {k: sum(map(len, v.values())) for k, v in stats["hits"].items()},
        )
    ensure(pools, "no instruction data")
    record = dict(totals=totals, pools=pools, excluded={t: sorted(v) for t, v in hits.items()})
    print("protected", totals, "excluded", {k: len(v) for k, v in hits.items()})
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    if RECEIPT.exists():
        ensure(read(RECEIPT) == record, "would change flagged items")
    else:
        write_json(RECEIPT, record)
    return record


def checked_practice(root):
    """Later arithmetic sets were screened before packing and rechecked on their stored tokens."""
    groups = {
        "practice": ("",),
        "practice-extra": ("_more",),
        "practice-numbers": ("_number1", "_number2", "_number3"),
        "practice-decimal": ("_integer", "_decimal"),
        "practice-mixed": ("_mixed_a", "_mixed_b"),
    }
    datasets, receipts = {}, {}
    for tag, variants in groups.items():
        path = root / "audit" / (tag + ".json")
        if not path.is_file():
            continue
        report = read(path)
        styles = ("plain",) if tag == "practice-mixed" else ("plain", "named")
        expected = {f"tiny{v}_{style}" for v in variants for style in styles}
        if tag == "practice-mixed":
            ensure(
                report["checked"] == receipts.get("practice-decimal")
                and report["examples"] == 262144
                and report["each_kind"] == 131072,
                "unverified mixture inputs",
            )
        ensure(set(report["datasets"]) == expected, "missing arithmetic variants")
        ensure(report["near_matches"] == report["exact_matches"] == 0, "arithmetic overlaps changed")
        for name, meta in report["datasets"].items():
            manifest = read(root / "practice" / name / "manifest.json")
            ensure(
                meta == manifest and meta["name"] == name and meta["records"] > 0,
                "arithmetic data differ from screened data",
            )
            datasets[name] = meta
        receipts[tag] = digest(path)
    return datasets, receipts


def check_training_sets(root, models):
    """Connect math training in the selected lineages to both sets of overlap checks."""
    original = root / "audit" / "math-supervision.json"
    prior = read(original)["pools"]
    near = read(root / "audit" / "near-math.json")["pools"]
    ensure(set(prior) == set(near), "inconsistent math pools")
    practice, files = checked_practice(root)

    def check_source(key, sha256, records=None):
        ensure(key in prior, "unverified math source")
        exact, similar = prior[key], near[key]
        ensure(
            not exact["hits"]
            and exact["records"] == similar["records"]
            and (records is None or records == exact["records"])
            and exact["sha256"] == similar["sha256"] == sha256,
            "different math supervision",
        )

    for name, node in models.items():
        kind = node["kind"]
        if kind not in ("math", "rloo", "preference", "rejection"):
            continue
        cfg = read(root / "runs" / name / "run.json")["config"]
        if kind == "rloo":
            ensure(cfg["corpora"] and set(cfg["corpora"]) == set(cfg["pools"].split(",")), "policy pools")
            for key, values in cfg["corpora"].items():
                check_source(key, values["tokens.u16"])
            continue
        data = cfg["datasets"]
        ensure(data, "no supervised questions")
        for key, meta in data.items():
            if kind in ("preference", "rejection"):
                hashes = meta["source_hashes"]
                ensure(
                    hashes and set(hashes) == set(meta["settings"]["pools"].split(",")), "sampling pools"
                )
                for source, sha in hashes.items():
                    check_source(source, sha)
            elif key in practice:
                ensure(meta == practice[key], "different arithmetic training set")
            else:
                check_source(key, meta["digests"]["tokens.u16"], meta["records"])
    return dict(supervision=digest(original), **files)


def scores(folder, task, suite):
    from climb.math_changes import checked_scores

    return checked_scores(ROOT, folder, task, suite)


def compare(reference, candidate, suite):
    tasks = {"dev": TASKS[:1], "proxy": TASKS[1:2], "test": TASKS[2:]}[suite]
    a, b = [run_dir(n + "-math-" + suite) for n in (reference, candidate)]
    record = read(RECEIPT)
    rng = np.random.default_rng(417)
    results = {}
    for task in tasks:
        left, settings = scores(a, task, suite)
        right, other = scores(b, task, suite)
        ensure(settings == other, "different math settings")
        n = record["totals"][task]
        blocked = set(record["excluded"][task])
        ensure(len(left) == len(right) == n and blocked <= set(range(n)), "invalid item counts")
        for i, (x, y) in enumerate(zip(left, right, strict=True)):
            ensure(x["id"] == y["id"] == i, "math item order")
            ensure(x["correct"] in (0, 1) and y["correct"] in (0, 1), "invalid score")
        keys = [i for i in range(n) if i not in blocked]
        value, _ = paired_accuracy(
            [left[i]["correct"] for i in keys], [right[i]["correct"] for i in keys], rng, 10000
        )
        results[task + "/correct"] = value
        print(task, len(blocked), value)
    destination = ROOT / "audit" / "near-math-pairs"
    destination.mkdir(exist_ok=True, parents=True)
    write_json(
        destination / f"{b.name}-vs-{a.name}.json",
        dict(
            reference=a.name,
            candidate=b.name,
            audit=digest(RECEIPT),
            results=results,
            reps=10000,
            clean=True,
            measure={"dev": "mathdev", "proxy": "mathproxy", "test": "math"}[suite],
            filter="exclude similar math prompts",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", nargs=2, metavar=("REFERENCE", "CANDIDATE"))
    parser.add_argument("--suite", choices=("dev", "proxy", "test"), default="dev")
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare, args.suite)
    else:
        build()
