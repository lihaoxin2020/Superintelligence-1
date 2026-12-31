"""Export local inference bundles with FP32 safetensors. No optimizer, telemetry or remote code."""
import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from climb.architecture import PAIR_SCHEME, SLOTS, WIDTH, PilotConfig, architecture
from climb.checkpoint import load_model
from climb.decode import Decoder
from climb.fetch import digest, raw_path
from climb.math_eval import chat_prompt
from climb.runtime import nparams, revision, write_json

VERSION = "si1-climb-1"
MODEL_KEYS = (
    "vocab_size",
    "d_model",
    "n_layers",
    "n_heads",
    "n_kv_heads",
    "d_ff",
    "max_seq_len",
    "rope_theta",
    "rope_local_theta",
    "sliding_window",
    "global_attention_every",
    "logit_softcap",
    "tie_embeddings",
    "qk_norm",
    "sandwich_norm",
    "value_residual",
    "gated_attention",
    "attn_res_blocks",
    "bigram",
)


def write_weights(model, folder):
    f = folder / "model.safetensors"
    state = model.state_dict()
    if model.cfg.tie_embeddings:
        if model.lm_head.weight is not model.tok_emb.weight:
            raise ValueError("word embeddings are not tied")
        del state["lm_head.weight"]
    save_file({k: t.detach().cpu().contiguous() for k, t in state.items()}, f, metadata={"format": "pt"})
    receipt = dict(
        model={k: getattr(model.cfg, k) for k in MODEL_KEYS},
        parameters=nparams(model),
        weights_sha256=digest(f),
        format=VERSION,
    )
    if model.cfg.bigram:
        # The lookup rule affects predictions without changing any tensor shape.
        receipt["pair_lookup"] = dict(scheme=PAIR_SCHEME, rows=SLOTS, width=WIDTH)
    return receipt


def read_weights(folder, meta):
    path = folder / "model.safetensors"
    if meta["format"] != VERSION or digest(path) != meta["weights_sha256"]:
        raise ValueError("unexpected model format or checksum mismatch")
    if set(meta["model"]) != set(MODEL_KEYS):
        raise ValueError("missing or unexpected model settings")
    cfg = PilotConfig(**meta["model"])
    if cfg.bigram and meta.get("pair_lookup") != dict(scheme=PAIR_SCHEME, rows=SLOTS, width=WIDTH):
        raise ValueError("unrecognized bigram lookup configuration")
    m = architecture(cfg)
    state = load_file(path, device="cpu")
    if cfg.tie_embeddings:
        state["lm_head.weight"] = state["tok_emb.weight"]
    m.load_state_dict(state, strict=True)
    if nparams(m) != meta["parameters"]:
        raise ValueError("parameter count differs on reload")
    return m.eval()


def load_bundle(folder):
    folder = Path(folder)
    meta = json.loads((folder / "bundle.json").read_text())
    tokenizer = folder / "tokenizer.json"
    if digest(tokenizer) != meta["tokenizer_sha256"]:
        raise ValueError("tokenizer mismatch")
    return read_weights(folder, meta), Tokenizer.from_file(str(tokenizer))


@torch.inference_mode()
def export(name, out):
    destination = out / name
    model, source = load_model(name, device="cpu")
    if destination.exists():
        raise FileExistsError(destination)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out, prefix="in-progress-") as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir()
        meta = write_weights(model, stage)
        tok = stage / "tokenizer.json"
        shutil.copyfile(raw_path("released") / tok.name, tok)
        meta.update(checkpoint=source, name=name, tokenizer_sha256=digest(tok), revision=revision())
        write_json(stage / "bundle.json", meta)
        restored, tokenizer = load_bundle(stage)
        reloaded = restored.state_dict()
        for k, v in model.state_dict().items():
            if not torch.equal(v, reloaded[k]):
                raise ValueError(f"changed weight {k}")
        ids = torch.tensor(
            [tokenizer.encode("A train travels at a speed of", add_special_tokens=False).ids]
        )
        torch.testing.assert_close(model(ids), restored(ids), rtol=0, atol=0)
        stage.rename(destination)
        print(name, meta["parameters"], meta["weights_sha256"], "exact reload", flush=True)


@torch.inference_mode()
def rank_options(model, tok, question, options, support=None):
    """Score user-supplied endings with the ARC or SciQ prompt, without labels or logging."""
    from climb.choices import batches, log_likelihoods, tokenize_option

    endings = [opt.strip() for opt in options]
    if not question.strip() or len(endings) < 2 or not all(endings) or len(set(endings)) != len(endings):
        raise ValueError("provide a question and at least two distinct, nonempty endings")
    if support is not None and not support.strip():
        raise ValueError("omit --support when there is no passage")
    prompt = (
        (support.lstrip() + "\n" if support is not None else "") + "Question: " + question + "\nAnswer:"
    )
    width = model.cfg.max_seq_len
    prefix = len(tok.encode(prompt, add_special_tokens=False).ids)
    items = []
    for i, option in enumerate(endings):
        sequence, count = tokenize_option(tok, prompt, option, width)
        if len(sequence) != prefix + count:
            raise ValueError("shorten the question, passage or endings to avoid truncation")
        items.append((sequence, count, 0, i))
    values = [0.0] * len(endings)
    for block in batches(items, 64, 8192):
        scores = log_likelihoods(model, block)
        if not torch.isfinite(scores).all():
            raise ValueError("nonfinite score")
        for (_, _, _, idx), score in zip(block, scores.tolist(), strict=True):
            values[idx] = score
    normalized = [v / len(end) for v, end in zip(values, endings, strict=True)]
    return dict(
        total=endings[max(range(len(values)), key=values.__getitem__)],
        per_character=endings[max(range(len(normalized)), key=normalized.__getitem__)],
        scores=[
            dict(option=opt, tokens=count, total=values[i], per_character=normalized[i])
            for opt, (_, count, _, i) in zip(endings, items, strict=True)
        ],
    )


def rank(folder, question, options, support, device):
    model, tok = load_bundle(folder)
    if device == "cuda":
        model = model.cuda().bfloat16()
    answer = rank_options(model, tok, question, options, support)
    print("Top by total log likelihood   ", answer["total"])
    print("Top per character             ", answer["per_character"])
    print("\n   Total   Per char.  Tokens   Ending")
    for row in answer["scores"]:
        print(f"{row['total']:8.3f}   {row['per_character']:8.3f}   {row['tokens']:5}   {row['option']}")


@torch.inference_mode()
def generate(folder, prompt, math, limit, device):
    m, tok = load_bundle(folder)
    if device == "cuda":
        m = m.cuda().bfloat16()
    prefix = chat_prompt(prompt) if math else prompt
    ids = tok.encode(prefix, add_special_tokens=False).ids
    if not ids or limit < 1 or len(ids) + limit > m.cfg.max_seq_len:
        raise ValueError("prompt and generation do not fit the model context")
    decoder = Decoder(m, 1, len(ids) + limit)
    result = decoder.generate([ids], limit)[0]
    print(tok.decode(result, skip_special_tokens=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="task", required=True)
    save = sub.add_parser("export")
    save.add_argument("name", nargs="+")
    save.add_argument("--out", type=Path, required=True)
    sample = sub.add_parser("generate")
    sample.add_argument("folder", type=Path)
    sample.add_argument("prompt")
    sample.add_argument("--math", action="store_true")
    sample.add_argument("--tokens", type=int, default=64)
    sample.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    choose = sub.add_parser("rank", help="Score possible answers to a question locally")
    choose.add_argument("folder", type=Path)
    choose.add_argument("question")
    choose.add_argument("options", nargs="+")
    choose.add_argument("--support", help="Optional SciQ-style passage")
    choose.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.task == "export":
        for name in args.name:
            export(name, args.out)
    elif args.task == "rank":
        rank(args.folder, args.question, args.options, args.support, args.device)
    else:
        generate(args.folder, args.prompt, args.math, args.tokens, args.device)
