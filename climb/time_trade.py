"""Compare spending extra compute on text pretraining or arithmetic practice."""

from climb.arithmetic_ladder import history
from climb.checkpoint import run_dir
from climb.explanations import H, REPS, SEED, SUITES, effects
from climb.fetch import ROOT, digest
from climb.ledger import entry
from climb.lessons import lesson, match
from climb.near_math import RECEIPT, scores
from climb.reproduce import check_scale
from climb.runtime import write_json
from climb.shortlist import text_loss
from climb.verify import ensure, read


K = "k01-mix-73m-500m"
NAMES = ("k01-practice", "k01-practice-fresh", "h-tiny-plain", "h-tiny-fresh")
POOLS = (
    "equations*2,agreed,rephrased_equations,tiny_plain",
    "equations*8,agreed*4,rephrased_equations*4,tiny_plain,tiny_more_plain",
)
# Order is K short, K long, H short, H long. Trade is K long minus H short.
CONTRASTS = {
    "practice_k": (-1, 1, 0, 0),
    "practice_h": (0, 0, -1, 1),
    "pretrain_short": (-1, 0, 1, 0),
    "pretrain_long": (0, -1, 0, 1),
    "trade": (0, 1, -1, 0),
    "interaction": (1, -1, -1, 1),
}


def comparisons(rows, excluded=()):
    return effects(rows, excluded, contrasts=CONTRASTS)


def cost(parent, row):
    ensure(
        parent["status"] == "matched"
        and parent["method"] == "pretrain"
        and parent["name"] == row["parent"]
        and parent["checkpoint"] == row["source_sha256"],
        "unverified arithmetic starting point",
    )
    return dict(
        row,
        pretrain=parent["tokens"],
        pretrain_s=parent["active_s"],
        active_s=parent["active_s"] + row["seconds"],
    )


def study():
    models = []
    manifests = []
    settings = {}
    for parent, tokens in ((K, 500_000_000), (H, 2_500_000_000)):
        job = entry(run_dir(parent), ROOT / "audit" / "runs" / (parent + "-online.json"), weights=True)
        folder = ROOT / "corpus" / f"extended-{tokens}-1337"
        meta = read(folder / "manifest.json")
        cfg = read(run_dir(parent) / "run.json")["config"]
        ensure(
            job["tokens"] == tokens
            and meta["sha256"] == cfg["data_hash"]
            and cfg["parameters"] == 72_945_683
            and cfg["attn_res_blocks"] == 5
            and cfg["seed"] == cfg["data_seed"] == 1337,
            "pretraining model or data mismatch",
        )
        manifests.append(meta)
        for i, pools in enumerate(POOLS):
            name = NAMES[len(models)]
            summary, fit = lesson(name)
            ensure(fit["lr"] == 0.0002 and fit["pools"] == pools, "different arithmetic lesson")
            row = cost(job, summary)
            before = text_loss(parent, job["checkpoint"])
            steps = history(name)
            count = sum(v["train/batch_examples"] for v in steps)
            ensure(count == 307389 * (1 if i == 0 else 4), "wrong example count")
            if parent == K:
                settings[i] = fit, steps
            else:
                old, earlier = settings[i]
                match(old, fit, earlier, steps)
            models.append(dict(row, examples=count, before=before))
    check_scale(*manifests)
    screen = read(RECEIPT)
    contrasts = []
    for suffix, task, n in SUITES:
        cells = [scores(run_dir(f"{k}-math-{suffix}"), task, suffix) for k in NAMES]
        ensure(all(c == cells[0][1] and len(r) == n for r, c in cells), "scores are not comparable")
        ensure(screen["totals"][task] == n, "screen population changed")
        for filtered in (False, True):
            remove = screen["excluded"][task] if filtered else ()
            results = comparisons([r for r, c in cells], remove)
            contrasts.extend(
                dict(task=task, filtered=filtered, comparison=k, **r) for k, r in results.items()
            )
    return dict(models=models, contrasts=contrasts, seed=SEED, reps=REPS, screen=digest(RECEIPT))


if __name__ == "__main__":
    result = study()
    write_json(ROOT / "audit" / "time_trade.json", result)
    for row in result["models"]:
        print(
            row["name"],
            round(row["gsm"] * 512),
            round(row["proxy"] * 1024),
            round(row["text"], 5),
            round(row["active_s"], 2),
        )
    for row in result["contrasts"]:
        print(
            row["task"],
            row["filtered"],
            row["comparison"],
            row["n"],
            *[round(row[k] * 100, 3) for k in ("delta", "low", "high")],
        )
