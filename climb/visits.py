"""Audit which questions actually trained a policy under a fixed number of draws."""

from collections import Counter
import hashlib
import json

import numpy as np

from climb.fetch import ROOT, digest
from climb.joint import development
from climb.math_eval import STOPS
from climb.policy_data import question_groups, reward, unpack
from climb.policy_stats import history, summarize
from climb.runtime import write_json
from climb.shortlist import text_loss
from climb.verify import ensure, read

TRIALS = (("r-visit-two", 2, 4), ("r-visit-four", 4, 2), ("r-visit-eight", 8, 1), ("r-online-32k", 4, 1))


def signal(visits, draws, repeats, distinct):
    """Use prompt identity rather than position. A question can contribute at several visits."""
    counts = Counter()
    mixed = Counter()
    any_hit = set()
    for key, hits in visits:
        ensure(0 <= hits <= draws and isinstance(hits, int), "bad reward count")
        counts[key] += 1
        if hits:
            any_hit.add(key)
            if hits < draws:
                mixed[key] += 1
    ensure(len(counts) == distinct and set(counts.values()) == {repeats}, "question multiplicity")
    active = sum(mixed.values())
    return counts.keys(), dict(
        questions=distinct,
        visits=sum(counts.values()),
        ever_rewarded=len(any_hit),
        ever_mixed=len(mixed),
        repeatedly_mixed=sum(n > 1 for n in mixed.values()),
        mixed_visits=active,
        contributing_attempts=active * draws,
        share_contributing=active / sum(counts.values()),
    )


def responses(tasks, actions, tok, draws, logs):
    for group, matrix, log in zip(tasks, actions, logs, strict=True):
        sequences = unpack(matrix)
        ensure(len(sequences) == len(group) * draws, "wrong sample count")
        mixed = total = 0
        for i, (prompt, target, pool, index) in enumerate(group):
            hits = 0
            for seq in sequences[i * draws : (i + 1) * draws]:
                finished = seq[-1] in STOPS
                text = tok.decode(seq[:-1] if finished else seq, skip_special_tokens=False)
                hits += reward(text, target, finished)[0]
            total += hits
            mixed += 0 < hits < draws
            yield (pool, index, tuple(prompt), target), hits
        ensure(total == log["rollout/rewarded"] and mixed == log["rollout/mixed"], "reward mismatch")


def collect(name, draws, passes):
    folder = ROOT / "runs" / name
    run, rows = history(folder)
    cfg = run["config"]
    proof = read(ROOT / "audit" / "runs" / f"{name}-online.json")
    archive = folder / "actions.u16"
    count = 131072 // (draws * passes)
    expected = dict(
        epochs=passes,
        count=count,
        width=512 // draws,
        draws=draws,
        steps=256,
        seed=1337,
        cache="bf16",
        minimum=32,
        lr=2e-6,
        limit=320,
        temperature=1.0,
        capacity=512,
        pools="gsm,agreed,orca,gsm_aug",
        normalizer=512 * 128,
    )
    ensure(all(cfg[k] == v for k, v in expected.items()), "fixed-attempt settings")
    ensure(proof["source"] == "released" and proof["actions"] == digest(archive), "wrong archive")
    tok, tasks, source = question_groups(cfg["pools"], count, cfg["width"], 1337, 192, passes)
    ensure(all(cfg[k] == v for k, v in source.items()), "prompt schedule changed")
    actions = np.memmap(archive, mode="r", dtype="<u2").reshape(-1, 512, 320)
    keys, summary = signal(responses(tasks, actions, tok, draws, rows), draws, passes, count)
    totals = summarize(rows)
    ensure(
        summary["contributing_attempts"] == proof["examples"] == totals["mixed"] * draws
        and totals["attempts"] == proof["attempts"] == 131072
        and totals["learning_labels"] == proof["labels"],
        "training count mismatch",
    )
    prompt_set = hashlib.sha256()
    for item in sorted(keys):
        prompt_set.update((repr(item) + "\n").encode())
    sha = proof["sha256"]
    result = dict(
        name=name,
        sha256=sha,
        base=cfg["initial"]["sha256"],
        schedule=cfg["prompt_hash"],
        question_set=prompt_set.hexdigest(),
        passes=passes,
        draws=draws,
        **summary,
        **{
            key: totals[key]
            for key in (
                "steps",
                "attempts",
                "generated",
                "success",
                "learning_labels",
                "rollout_s",
                "learn_s",
                "loop_s",
                "peak_live_gib",
            )
        },
        gsm=development(name, sha, "-math-dev", "gsm8k-dev/pass1"),
        proxy=development(name, sha, "-math-proxy", "openmath-proxy/pass1"),
        text=text_loss(name, sha),
    )
    return keys, result


def compare(trials):
    first, second, third, other = [key for key, row in trials]
    ensure(first == second == third and first < other, "prompt sets are not matched")
    results = [row for key, row in trials]
    ensure(len({r["base"] for r in results}) == 1, "different public weights")
    return results


if __name__ == "__main__":
    data = compare([collect(*trial) for trial in TRIALS])
    write_json(ROOT / "audit" / "visits.json", data)
    for row in data:
        print(json.dumps(row))
