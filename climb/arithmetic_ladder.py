"""Apply a matched arithmetic lesson across the pretraining ladder."""

import argparse
import json

import torch

from climb.architecture import PilotConfig, architecture
from climb.checkpoint import load_model, run_dir
from climb.fetch import ROOT, SOURCES, digest, raw_path
from climb.ledger import entry
from climb.lessons import H, lesson, match
from climb.runtime import nparams, write_json
from climb.shortlist import text_loss
from climb.verify import ensure, read

BARE = "bare-73m"
PILOT = "a01-si1-73m-500m"
PARENTS = {
    "zero-practice": BARE,
    "a01-practice": PILOT,
    "b01-practice": "b01-token-73m-500m",
    "g08-practice": "g08-rates-73m-500m",
    "g09-practice": "g09-routed-73m-500m",
    "k01-practice": "k01-mix-73m-500m",
    "r-practice": "released",
    "r-practice-low": "released",
}
ROUTED = {H, "g09-routed-73m-500m", "k01-mix-73m-500m"}
STYLES = ("h-tiny-plain", "h-tiny-named")


def initialize():
    """Create an untrained control from the recorded pilot config. Refuse to replace a checkpoint."""
    settings = read(run_dir(PILOT) / "training.json")["config"]
    cfg = PilotConfig(**settings)
    ensure(cfg.seed == 1337 and not cfg.attn_res_blocks and not cfg.bigram, "unexpected initialization")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg.seed)
        model = architecture(cfg)
    ensure(nparams(model) == 72_903_699, "initial model size")
    folder = run_dir(BARE)
    if not folder.exists():
        folder.mkdir()
        path = folder / "latest.pt"
        torch.save(
            dict(model=model.state_dict(), config=settings, step=0, stage="initial", complete=True), path
        )
        write_json(folder / "complete.json", dict(seed=cfg.seed, checkpoint_sha256=digest(path)))
    saved, info = load_model(BARE, device="cpu")
    ensure(
        info["stage"] == "initial" and info["step"] == 0 and saved.cfg == cfg, "expected initial weights"
    )
    expected = model.state_dict()
    actual = saved.state_dict()
    ensure(
        actual.keys() == expected.keys() and all(torch.equal(actual[k], v) for k, v in expected.items()),
        "initial tensor mismatch",
    )
    return info


def choose_style(stats):
    ensure(set(stats) == set(STYLES), "expected both styles")
    return min(STYLES, key=lambda k: (-stats[k]["proxy"], -stats[k]["gsm"], k))


def check_equal(a, b, steps_a, steps_b, *, lower=False):
    """Normalize only the known differences from the chosen H01 run."""
    ensure(a["lr"] == 0.0002 and b["lr"] == (0.00005 if lower else 0.0002), "unexpected peak rate")
    factor = 4 if lower else 1
    actual = [dict(row, **{"optim/lr": row["optim/lr"] * factor}) for row in steps_b]

    def settings(cfg):
        return {k: v for k, v in cfg.items() if k not in ("parameters", "route_kernel")}

    match(settings(a), dict(settings(b), lr=a["lr"]), steps_a, actual)


def history(name):
    return list(map(json.loads, (run_dir(name) / "metrics.jsonl").read_text().splitlines()))


def parent_info(key):
    if key == BARE:
        return key, initialize()["sha256"], 0
    if key == "released":
        return SOURCES["released"]["repo"], digest(raw_path("released") / "model.safetensors"), None
    row = entry(run_dir(key), ROOT / "audit" / "runs" / f"{key}-online.json", weights=True)
    ensure(row["method"] == "pretrain" and row["status"] == "matched", "unverified pretraining")
    ensure(row["tokens"] == (2_500_000_000 if key == H else 500_000_000), "pretraining positions")
    return key, row["checkpoint"], row["tokens"]


def compare():
    styles = {k: lesson(k) for k in STYLES}
    winner = choose_style({k: rec[0] for k, rec in styles.items()})
    ref, cfg = styles[winner]
    ensure(
        cfg["pools"] == "equations*2,agreed,rephrased_equations,tiny_" + winner.split("-")[-1],
        "unexpected training pools",
    )
    baseline = history(winner)
    ensure(sum(r["train/batch_examples"] for r in baseline) == 307389, "unexpected examples")
    schedule = {n: p for n, p in PARENTS.items() if p != "released"}
    schedule[winner] = H
    schedule.update({n: p for n, p in PARENTS.items() if p == "released"})
    rows = []
    for name, parent in schedule.items():
        row, actual = (ref, cfg) if name == winner else lesson(name)
        source, checksum, positions = parent_info(parent)
        ensure(row["parent"] == source and row["source_sha256"] == checksum, "unexpected training parent")
        routed = parent in ROUTED
        ensure(
            actual["parameters"] == (72945683 if routed else 72903699)
            and bool(actual.get("route_kernel")) == routed,
            "unexpected architecture",
        )
        check_equal(cfg, actual, baseline, history(name), lower=name == "r-practice-low")
        rows.append(
            dict(
                row,
                pretrain=positions,
                source=parent,
                parameters=actual["parameters"],
                before=text_loss(parent, checksum),
                examples=307389,
            )
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initialize", action="store_true")
    if parser.parse_args().initialize:
        print(initialize())
    else:
        results = compare()
        write_json(ROOT / "audit" / "arithmetic_ladder.json", results)
        for r in results:
            print(
                r["name"],
                round(512 * r["gsm"]),
                round(1024 * r["proxy"]),
                round(r["text"], 5),
                round(r["seconds"], 1),
            )
