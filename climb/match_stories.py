"""Construct a length-matched public training control for the hosted word problems."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import random

import numpy as np

from climb.adapt_data import plan
from climb.fetch import ROOT
from climb.instruction import Corpus, Writer
from climb.runtime import write_json
from climb.verify import ensure

SOURCES = ("gsm", "equations", "agreed", "rephrased")
SEED = 18861


@dataclass(frozen=True)
class Row:
    pool: str
    index: int
    width: int
    prompt: int


def public_rows(corpora):
    """An equation extraction can fall back to verbatim GSM. Count identical sequences once."""
    seen = set()
    for key, corpus in corpora.items():
        for i in range(len(corpus)):
            ids, split = corpus[i]
            signature = (hashlib.sha256(memoryview(ids)).digest(), split)
            if signature not in seen:
                seen.add(signature)
                yield Row(key, i, len(ids), split)


def select(lengths, prompts, candidates):
    """Choose by length only, then exchange equal-width examples to match the total targets."""
    wanted, free = defaultdict(list), defaultdict(list)
    for i, width in enumerate(lengths):
        wanted[int(width)].append(i)
    for row in candidates:
        free[row.width].append(row)
    rng = random.Random(SEED)
    if len(lengths) != len(prompts) or not len(lengths):
        raise ValueError("invalid target lengths")
    chosen, replaceable = {}, []
    for width, indices in sorted(wanted.items()):
        unused = free[width]
        if not unused:
            raise ValueError(f"no public records of length {width}")
        rng.shuffle(unused)
        rng.shuffle(indices)
        # Consume complete copies of the length bin before the last, partial draw.
        full = len(indices) - len(indices) % len(unused)
        for j, i in enumerate(indices[:full]):
            chosen[i] = unused[j % len(unused)]
        for i in indices[full:]:
            best = min(unused, key=lambda r: abs(r.prompt - int(prompts[i])))
            chosen[i] = best
            unused.remove(best)
            replaceable.append(i)
    # A change of one prompt token at fixed width removes one assistant token.
    delta = sum(map(int, prompts)) - sum(r.prompt for r in chosen.values())
    while delta:
        direction = 1 if delta > 0 else -1
        # Prefer changes that shrink the discrepancy from the individual story.
        replaceable.sort(key=lambda i: direction * (chosen[i].prompt - int(prompts[i])))
        before = delta
        for i in replaceable:
            old = chosen[i]
            unused = free[old.width]
            viable = [r for r in unused if 0 < direction * (r.prompt - old.prompt) <= abs(delta)]
            if not viable:
                continue
            new = min(viable, key=lambda r: abs(r.prompt - int(prompts[i])))
            chosen[i] = new
            unused.remove(new)
            unused.append(old)
            delta -= new.prompt - old.prompt
            if not delta:
                break
        if delta == before:
            raise ValueError("cannot match label count by equal-width exchanges")
    # Monotone matching gives the smallest squared prompt gap for this subset in each bin.
    for indices in wanted.values():
        rows = sorted((chosen[i] for i in indices), key=lambda r: r.prompt)
        chosen.update(zip(sorted(indices, key=lambda i: prompts[i]), rows, strict=True))
    return [chosen[i] for i in range(len(lengths))]


def check_plan(stories, control):
    base = {key: Corpus(key) for key in ("gsm", "gsm_aug", "math_aug")}
    reps = dict(gsm=2, gsm_aug=1, math_aug=1, extra=1)
    schedules = [plan(dict(**base, extra=data), reps, 1, 12288, 1337) for data in (stories, control)]
    ensure(schedules[0] == schedules[1], "example order")
    ensure(np.array_equal(stories.lengths, control.lengths), "padded shapes")
    differences = control.prompts.astype("int64") - stories.prompts.astype("int64")
    ensure(differences.sum() == 0, "total labels")
    gaps = []
    for _, group in schedules[0]:
        gaps.append(sum(int(differences[i]) for key, i in group if key == "extra"))
    return dict(
        updates=len(gaps),
        same_labels=gaps.count(0),
        max_step_label_gap=max(map(abs, gaps)),
        max_example_gap=int(np.abs(differences).max()),
        mean_example_gap=float(np.abs(differences).mean()),
    )


def create():
    stories = Corpus("stories")
    sources = {key: Corpus(key) for key in SOURCES}
    rows = select(stories.lengths, stories.prompts, list(public_rows(sources)))
    writer = Writer("matched")
    for row in rows:
        ids, split = sources[row.pool][row.index]
        ensure(len(ids) == row.width and split == row.prompt, "public sequence")
        writer.add(ids, split)
    writer.finish({k: v.meta["digests"] for k, v in dict(**sources, stories=stories).items()})
    control = Corpus("matched")
    result = dict(
        seed=SEED,
        counts=dict(Counter(r.pool for r in rows)),
        distinct_records=len(set(rows)),
        records=len(rows),
        positions=len(control.raw) - len(rows),
        labels=control.meta["labels"],
        digests=control.meta["digests"],
        **check_plan(stories, control),
    )
    print(result)
    write_json(ROOT / "audit" / "matched.json", result)


if __name__ == "__main__":
    create()
