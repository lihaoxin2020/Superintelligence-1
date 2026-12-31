"""Compare two cooldown lengths across paired 500M training histories."""
import argparse
import math

from climb.fetch import ROOT
from climb.ledger import entry
from climb.repeat_effects import MODELS
from climb.replication import summarize, tuned_pair
from climb.report import journal
from climb.runtime import write_json
from climb.seed_pairs import SEEDS, load_pair
from climb.verify import ensure, read


def verify_config(before, after, key):
    ensure(before[key] == 0.10 and dict(before, **{key: 0.30}) == after, "different recipe")


def compare_steps(before, after):
    """Independently reconstruct the two rates. The first phase-two update crosses 350M."""
    ensure(len(before) == len(after) == 3815, "wrong training length")
    for step, (a, b) in enumerate(zip(before, after, strict=True), 1):
        tokens = min(step * 131_072, 500_000_000)
        ensure(a["train/labels"] == b["train/labels"] > 0, "different targets")
        for row, steps in ((a, 381), (b, 1144)):
            scale = min(1, step / 100) - 0.9 * math.sqrt(max(0, step - 3815 + steps) / steps)
            ensure(
                row["progress/step"] == step
                and row["progress/tokens"] == tokens
                and row["progress/phase"] == 1 + int(tokens > 350_000_000),
                "different exposure",
            )
            for key, peak in (("optim/lr", 0.0048), ("optim/muon_lr", 0.0024)):
                ensure(math.isclose(row[key], peak * scale, rel_tol=1e-12), "wrong learning rate")

    def ratio(start, key):
        return math.fsum(r[key] for r in after[start:]) / math.fsum(r[key] for r in before[start:])

    out = {}
    for offset, name in ((0, "total"), (2670, "phase_two")):
        value = ratio(offset, "optim/lr")
        ensure(math.isclose(value, ratio(offset, "optim/muon_lr")), "inconsistent rate ratios")
        out[name + "_ratio"] = value
    return out


def compare(i):
    items = []
    names = [MODELS[key][i] for key in ("extended", "cool")]
    for name in names:
        folder = ROOT / "runs" / name
        item = entry(folder, ROOT / "audit" / "runs" / (name + "-online.json"), weights=True)
        ensure(
            item["status"] == "matched"
            and item["seed"] == SEEDS[i]
            and item["parameters"] == 72_945_683
            and item["tokens"] == 500_000_000,
            "unverified model",
        )
        cfg = read(folder / "run.json")["config"]
        ensure(
            cfg["recipe"] == "extended"
            and cfg["micro"] == 16
            and cfg["accumulation"] == 4
            and cfg["data_seed"] == 1337,
            "training settings",
        )
        items.append((cfg, read(folder / "training.json")["config"], journal(folder)))
    a, b = items
    verify_config(a[0], b[0], "cooldown")
    verify_config(a[1], b[1], "cooldown_fraction")
    return compare_steps(a[2], b[2])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", action="store_true")
    args = parser.parse_args()
    ratios = compare(0)
    print("Schedule ratios", ratios)
    if args.first:
        return
    ensure(compare(1) == ratios, "rate sums changed with seed")
    left = tuned_pair("extended")
    right = load_pair(MODELS["cool"], "extended", 72_945_683)
    results = summarize(left, right)
    out = ROOT / "audit" / "seeds"
    out.mkdir(parents=True, exist_ok=True)
    write_json(
        out / "cool-vs-extended.json",
        dict(reference="extended", candidate="cool", schedules=ratios, **results),
    )
    print("Mean", results["results"]["mean"])
    print("Science", results["results"]["science"])


if __name__ == "__main__":
    main()
