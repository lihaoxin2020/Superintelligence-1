"""Compare how far one arithmetic lesson moves the weights of two 500M models."""
import math

import torch

from climb.arithmetic_ladder import history, parent_info
from climb.checkpoint import run_dir
from climb.fetch import ROOT, digest
from climb.fit import learning_rate
from climb.lessons import lesson, match
from climb.runtime import write_json
from climb.shortlist import text_loss
from climb.verify import ensure, read

B = "b01-token-73m-500m"
G = "g08-rates-73m-500m"
PEAK = 0.0002
MODELS = {
    "b01-practice": (B, PEAK),
    "g08-practice": (G, PEAK),
    "g08-practice-high": (G, 0.0006),
    "b01-practice-low": (B, PEAK / 3),
}
GROUPS = ("embedding", "attention", "mlp", "other")


def displacement(before, after):
    """Pool the squared entries before computing each RMS. Omit the tied output copy."""
    ensure(before.keys() == after.keys(), "different parameters")
    for state in (before, after):
        ensure(torch.equal(state["tok_emb.weight"], state["lm_head.weight"]), "expected tied embedding")
    sums = {k: [0, 0.0, 0.0] for k in GROUPS}
    for key, p in before.items():
        if key == "lm_head.weight":
            continue
        q = after[key]
        ensure(p.shape == q.shape, "weight shape mismatch")
        if key == "tok_emb.weight":
            group = "embedding"
        elif p.ndim == 2 and ".attn." in key:
            group = "attention"
        elif p.ndim == 2 and ".mlp." in key:
            group = "mlp"
        else:
            ensure(p.ndim <= 1, "unclassified matrix")
            group = "other"
        totals = sums[group]
        totals[0] += p.numel()
        totals[1] += p.double().square().sum().item()
        totals[2] += (q.double() - p.double()).square().sum().item()
    result = {}
    for k, (n, base, change) in sums.items():
        ensure(n > 0 and base > 0 and math.isfinite(base + change), "unexpected weight norm")
        result[k + "_n"] = n
        result[k + "_before"] = math.sqrt(base / n)
        result[k + "_change"] = math.sqrt(change / n)
        result[k + "_relative"] = math.sqrt(change / base)
    return result


def normalized(steps, peak):
    """Validate each recorded rate before substituting the common schedule for matching."""
    records = []
    for i, row in enumerate(steps, 1):
        ensure(
            row["progress/step"] == i
            and math.isclose(row["optim/lr"], learning_rate(i, len(steps), peak), rel_tol=1e-12),
            "different schedule",
        )
        records.append(dict(row, **{"optim/lr": learning_rate(i, len(steps), PEAK)}))
    return records


def weights(key, sha):
    path = run_dir(key) / "latest.pt"
    ensure(digest(path) == sha, "different weights")
    return torch.load(path, map_location="cpu", mmap=True, weights_only=False)["model"]


def domains(key, sha):
    stats = read(ROOT / "audit" / f"windows-{key}.json")
    ensure(stats["model"]["sha256"] == sha, "different text evaluation")
    return {
        k: sum(v[0] for v in blocks) / sum(v[1] for v in blocks) for k, blocks in stats["losses"].items()
    }


def study():
    result = []
    ref = None
    for name, (parent, rate) in MODELS.items():
        row, cfg = lesson(name)
        _, checksum, tokens = parent_info(parent)
        ensure(
            tokens == 500_000_000 and row["source_sha256"] == checksum and row["parent"] == parent,
            "unexpected pretraining model",
        )
        ensure(
            math.isclose(cfg["lr"], rate, rel_tol=1e-12) and cfg["parameters"] == 72_903_699,
            "incorrect model or rate",
        )
        ensure(cfg["pools"] == "equations*2,agreed,rephrased_equations,tiny_plain", "different pools")
        steps = normalized(history(name), rate)
        now = dict(cfg, lr=PEAK)
        if ref is None:
            ref = (now, steps)
        match(ref[0], now, ref[1], steps)
        scales = displacement(weights(parent, checksum), weights(name, row["sha256"]))
        ensure(sum(scales[g + "_n"] for g in GROUPS) == cfg["parameters"], "wrong parameter total")
        before = domains(parent, checksum)
        after = domains(name, row["sha256"])
        base = text_loss(parent, checksum)
        result.append(
            dict(
                row,
                before=base,
                perplexity_ratio=math.exp(row["text"] - base),
                **scales,
                **{k + "_change": after[k] - v for k, v in before.items()},
            )
        )
    return result


if __name__ == "__main__":
    rows = study()
    write_json(ROOT / "audit" / "fit_rates.json", rows)
    for v in rows:
        print(
            v["name"],
            round(v["gsm"] * 512),
            round(v["proxy"] * 1024),
            round(v["text"], 5),
            round(v["perplexity_ratio"], 4),
            [round(v[k + "_relative"], 4) for k in GROUPS],
        )
