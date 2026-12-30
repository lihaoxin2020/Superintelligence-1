"""How large is the learned pair feature on the same inputs as training progresses?"""

import argparse

import numpy as np
import torch
import torch.nn.functional as F

from climb.architecture import PAIR_SCHEME, PairLookup
from climb.checkpoint import run_dir
from climb.fetch import digest
from climb.pair_usage import BINS, OUT, SEQ
from climb.runtime import EOS, dev_data, dev_ids, write_json
from climb.verify import ensure, read


@torch.no_grad()
def magnitudes(inputs, embedding, lookup, seq=SEQ):
    """Compute FP32 norms before addition. Each context has its own history."""
    ids = torch.tensor(inputs.astype(np.int64)).view(-1, seq)
    rows = []
    for x in ids.split(4):
        word = F.embedding(x, embedding)
        feature = lookup(x)
        base = word.norm(dim=-1)
        signal = feature.norm(dim=-1)
        rows.append(torch.stack((base, signal), dim=-1).reshape(-1, 2))
    norms = torch.cat(rows).numpy().astype(np.float64)
    ensure(np.isfinite(norms).all() and (norms[:, 0] > 0).all(), "invalid norm")
    return norms


def describe(norms, groups):
    ensure(norms.shape == (len(groups), 2), "misaligned input groups")
    ensure(np.isin(groups, [-1, *range(len(BINS))]).all(), "unknown group")
    ensure((norms[groups == 0, 1] == 0).all(), "history at context or document boundary")
    result = {}
    for i, name in [(-2, "all_pairs"), *enumerate(BINS[1:], 1)]:
        base, signal = norms[groups > 0 if i == -2 else groups == i].T
        if len(base) == 0:
            continue
        ratio = signal / base
        p10, median, p90 = np.quantile(ratio, [0.10, 0.50, 0.90])
        result[name] = dict(
            positions=len(base),
            mean_word_norm=float(base.mean()),
            mean_pair_norm=float(signal.mean()),
            p10=float(p10),
            median=float(median),
            p90=float(p90),
            rms_ratio=float(np.sqrt(np.sum(signal**2) / np.sum(base**2))),
        )
    return result


def inspect(source):
    folder = run_dir(source)
    path = folder / "latest.pt"
    sha = digest(path)
    state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    if state["complete"]:
        ensure(read(folder / "complete.json")["checkpoint_sha256"] == sha, "weights changed")
    setup = read(OUT / "usage.json")
    train = read(folder / "training.json")
    launch = read(run_dir(train["args"]["name"]) / "run.json")
    ensure(
        launch["id"] == train["run_id"] and launch["config"].get("bigram_scheme") == PAIR_SCHEME,
        "mismatched lookup convention",
    )
    ensure(
        state["metrics"]["sha256_data"] == train["dataset"]["sha256"] == setup["sha256"], "different stream"
    )
    ensure(
        train["args"]["bigram"] and state["config"]["bigram"] and setup["scheme"] == PAIR_SCHEME,
        "unrecognized pair model",
    )
    ensure(
        setup["holdouts"] == dev_ids() and digest(OUT / "groups.npz") == setup["groups_sha256"],
        "different bins",
    )
    weights = state["model"]
    embedding = weights["tok_emb.weight"]
    lookup = PairLookup(embedding.shape[1]).eval()
    lookup.load_state_dict(
        {k.removeprefix("pair."): v for k, v in weights.items() if k.startswith("pair.")}, strict=True
    )
    all_norms, all_groups = [], []
    with np.load(OUT / "groups.npz", allow_pickle=False) as bins:
        for name, buf in dev_data().items():
            x = buf[:-1]
            ensure(np.array_equal(bins[name] == -1, x == EOS), "mask mismatch")
            all_norms.append(magnitudes(x, embedding, lookup))
            all_groups.append(bins[name])
    stats = describe(np.concatenate(all_norms), np.concatenate(all_groups))
    ensure(digest(path) == sha, "checkpoint changed during analysis")
    result = dict(
        source=source,
        step=state["step"],
        tokens=state["tokens_seen"],
        checkpoint=sha,
        groups=setup["groups_sha256"],
        exposure_positions=500_000_000,
        scheme=PAIR_SCHEME,
        stats=stats,
    )
    write_json(OUT / (source + "-norms.json"), result)
    print(
        source,
        state["step"],
        "median pair / word norm",
        {k: round(d["median"], 5) for k, d in stats.items()},
    )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", nargs="+")
    for name in cli.parse_args().source:
        inspect(name)
