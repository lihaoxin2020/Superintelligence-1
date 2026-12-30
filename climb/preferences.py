"""Generate local, verifiable math preference pairs and score them against a fixed reference."""
import argparse
from collections import Counter
import json
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from climb.adapt_data import pack_sft
from climb.checkpoint import load_model, run_dir
from climb.choices import selected_logits
from climb.decode import Decoder
from climb.fetch import ROOT, digest, raw_path
from climb.instruction import Corpus
from climb.math_eval import STOPS
from climb.math_extra import easy_checks
from climb.runtime import Journal, revision, write_json
from grpo import _extract_boxed, _has_think_format, extract_answer

ALLOWED = {"orca", "gsm", "gsm_aug", "stories", "agreed", "supplement", "rephrased"}


def label_samples(outputs, expected, tokenizer, budget):
    """Require a complete response on each side, with the same format and one final box."""
    good, bad = [], []
    counts = Counter()
    for out in outputs:
        text = tokenizer.decode(out, skip_special_tokens=False)
        answer = extract_answer(text)
        if (
            len(out) >= budget
            or len(out) < 12
            or not answer
            or not _has_think_format(text)
            or text.count("\\boxed{") != 1
            or _extract_boxed(text) is None
            or text.count("<think>") != 1
            or text.count("</think>") != 1
            or any(t < 0 or t >= 32000 for t in out)
        ):
            counts["invalid"] += 1
        elif answer == expected:
            counts["correct"] += 1
            if easy_checks(text)[1]:
                counts["contradiction"] += 1
            else:
                good.append(out)
        else:
            counts["wrong"] += 1
            bad.append(out)
    if not good or not bad:
        return None, counts
    # Never compare a malformed refusal or an unfinished trace with a fully worked answer.
    # Prefer a similar token count to reduce length as an incidental ranking signal.
    preferred, rejected = min(
        ((p, n) for p in good for n in bad),
        key=lambda pair: (abs(len(pair[0]) - len(pair[1])), len(pair[0])),
    )
    return (preferred + [STOPS[1]], rejected + [STOPS[1]]), counts


def prompts(corpora, count, seed, tok):
    result = []
    taken = set()
    rng = random.Random(seed)
    choices = [(name, i) for name, src in corpora.items() for i in range(len(src))]
    rng.shuffle(choices)
    for name, i in choices:
        ids, start = corpora[name][i]
        prefix = ids[:start].tolist()
        if tuple(prefix) in taken:
            continue
        target = extract_answer(tok.decode(ids[start:].tolist(), skip_special_tokens=True))
        if not target:
            continue
        taken.add(tuple(prefix))
        result.append((prefix, target, name, i))
        if len(result) == count:
            break
    if len(result) != count:
        raise ValueError(f"requested {count} distinct prompts, found {len(result)}")
    return sorted(result, key=lambda p: len(p[0]))


def audited_pools(spec):
    audit = json.loads((ROOT / "audit" / "math-supervision.json").read_text())
    sources = {}
    for name in spec.split(","):
        if name not in ALLOWED or name in sources:
            raise ValueError("expected unique audited math sources")
        sources[name] = Corpus(name)
        receipt = audit["pools"][name]
        if receipt["hits"] or receipt["sha256"] != sources[name].meta["digests"]["tokens.u16"]:
            raise ValueError("source was not cleared in the math overlap audit")
    return sources


@torch.inference_mode()
def sample(a):
    if (
        a.draws < 2
        or a.groups < 1
        or a.batch < a.draws
        or a.batch % a.draws
        or not 0 < a.temperature <= 2
        or a.budget < 16
    ):
        raise ValueError("invalid rollout settings")
    folder = run_dir(a.name)
    if (folder / "run.json").exists() or (folder / "pairs.jsonl").exists():
        raise FileExistsError(folder)
    sources = audited_pools(a.pools)
    tok = Tokenizer.from_file(str(raw_path("released") / "tokenizer.json"))
    data = prompts(sources, a.groups, a.seed, tok)
    torch.manual_seed(a.seed)
    model, parent = load_model(a.source)
    model.bfloat16()
    capacity = max(len(p[0]) for p in data) + a.budget
    decoder = Decoder(model, a.batch, capacity, temperature=a.temperature, stops=STOPS, graph=a.graph)
    args = {k: v for k, v in vars(a).items() if k != "wandb"}
    info = dict(
        parent=parent,
        settings=args,
        gpu=torch.cuda.get_device_name(),
        dtype="bfloat16",
        torch=str(torch.__version__),
        commit=revision(),
        source_hashes={k: v.meta["digests"]["tokens.u16"] for k, v in sources.items()},
    )
    logger = Journal(folder, info, "sample", a.wandb, group="math-pairs")
    totals = Counter()
    generated = used = 0
    size = a.batch // a.draws
    path = folder / "pairs.jsonl"
    # Keep all attempts local. This lets us independently reconstruct pair selection,
    # including the prompts which yielded no usable pair.
    samples_path = folder / "draws.jsonl"
    begin = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    try:
        with path.open("x") as dest, samples_path.open("x") as archive:
            for start in range(0, len(data), size):
                part = data[start : start + size]
                repeated = [p[0] for p in part for _ in range(a.draws)]
                draws = decoder.generate(repeated, a.budget)
                generated += sum(map(len, draws))
                for j, (prefix, answer, src, index) in enumerate(part):
                    samples = draws[j * a.draws : (j + 1) * a.draws]
                    archive.write(
                        json.dumps(dict(source=src, index=index, draws=samples), separators=(",", ":")) + "\n"
                    )
                    pair, stats = label_samples(samples, answer, tok, a.budget)
                    totals.update(stats)
                    if pair:
                        used += 1
                        dest.write(
                            json.dumps(
                                dict(
                                    prompt=prefix,
                                    positive=pair[0],
                                    negative=pair[1],
                                    source=src,
                                    index=index,
                                ),
                                separators=(",", ":"),
                            )
                            + "\n"
                        )
                dest.flush()
                archive.flush()
                done = start + len(part)
                elapsed = time.perf_counter() - begin
                logger.log(
                    {
                        "progress/tokens": generated,
                        "progress/groups": done,
                        "progress/fraction": done / a.groups,
                        "rollout/accepted": used,
                        "rollout/acceptance": used / done,
                        "rollout/correct": totals["correct"] / (done * a.draws),
                        "rollout/invalid": totals["invalid"] / (done * a.draws),
                        "rollout/flagged": totals["contradiction"],
                        "speed/tokens_per_s": generated / elapsed,
                        "speed/peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                    }
                )
        if not used:
            raise ValueError("no mixed-outcome groups")
        write_json(
            folder / "complete.json",
            dict(
                **info,
                counts=dict(totals),
                pairs=used,
                digest=digest(path),
                draws_sha256=digest(samples_path),
                generated_tokens=generated,
                seconds=time.perf_counter() - begin,
            ),
        )
    except BaseException:
        logger.close(1)
        raise
    logger.close()


class PairCorpus:
    def __init__(self, name, model_hash):
        folder = run_dir(name)
        self.meta = json.loads((folder / "complete.json").read_text())
        path = folder / "pairs.jsonl"
        if self.meta["parent"]["sha256"] != model_hash or self.meta["digest"] != digest(path):
            raise ValueError("pair source or content mismatch")
        self.pairs = []
        self.lengths = []
        self.widths = []
        for line in path.read_text().splitlines():
            x = json.loads(line)
            prefix = x["prompt"]
            seqs = [(np.asarray(prefix + x[k], dtype="<u2"), len(prefix)) for k in ("positive", "negative")]
            if not prefix or max(len(s) for s, _ in seqs) > 2048:
                raise ValueError("pair does not fit the model")
            self.pairs.append(seqs)
            self.lengths.append(max(len(s) for s, _ in seqs) - 1)
            self.widths.append(2)
        if len(self.pairs) != self.meta["pairs"] or not self.pairs:
            raise ValueError("expected a complete pair dataset")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        return self.pairs[i]


def sequence_scores(model, tensors, *, loss_kernel=False):
    ids, row, col, labels = tensors
    if loss_kernel:
        from climb.capped_loss import capped_loss

        raw = selected_logits(model, ids, row, col, raw_logits=True)
        cost, _ = capped_loss(raw, labels, model.cfg.logit_softcap)
        logp = -cost
    else:
        logits = selected_logits(model, ids, row, col)
        logp = -F.cross_entropy(logits.float(), labels, reduction="none")
    return logp.new_zeros(len(ids)).index_add(0, row, logp).reshape(-1, 2)


def preference_objective(policy, reference, labels, beta, weight):
    delta = policy - reference
    margin = beta * (delta[:, 0] - delta[:, 1])
    preference = F.softplus(-margin).mean()
    positive = -policy[:, 0].sum() / labels
    return preference + weight * positive, {
        "train/preference_loss": preference.detach(),
        "train/margin": margin.detach().mean(),
        "train/preferred_fraction": (margin.detach() > 0).float().mean(),
        "train/answer_nll": positive.detach(),
    }


def preference_loss(model, examples, reference, beta, positive_weight, *, loss_kernel=False):
    if reference is model or beta <= 0 or positive_weight < 0:
        raise ValueError("invalid preference configuration")
    flat = [seq for pair in examples for seq in pair]
    packed, positions = pack_sft(flat, next(model.parameters()).device)
    positive_labels = sum(len(seq) - start for seq, start in flat[::2])
    with torch.no_grad():
        ref = sequence_scores(reference, packed, loss_kernel=loss_kernel)
    policy = sequence_scores(model, packed, loss_kernel=loss_kernel)
    loss, stats = preference_objective(policy, ref, positive_labels, beta, positive_weight)
    return loss, stats, positions, len(packed[-1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--pools", default="gsm,agreed")
    ap.add_argument("--groups", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--draws", type=int, default=4)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--budget", type=int, default=320)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--graph", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--wandb", choices=("online", "offline", "disabled"), default="online")
    sample(ap.parse_args())
