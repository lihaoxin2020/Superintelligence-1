"""Assemble a local-only, offline inference archive for one verified model export."""
import argparse
import ast
import hashlib
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from climb.fetch import digest
from climb.portable import load_bundle

CODE = Path(__file__).resolve().parent
ASSETS = ("bundle.json", "model.safetensors", "tokenizer.json")
DEPS = ("numpy", "safetensors", "tokenizers", "torch")


def extract(source, names):
    """Reuse the implementation in this checkout without copying any training entry points."""
    lines = source.splitlines()
    wanted = set(names)
    picked = []
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef):
            name = node.name
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            name = node.targets[0].id
            first = node.lineno
        else:
            continue
        if name in wanted:
            picked.append("\n".join(lines[first - 1 : node.end_lineno]))
            wanted.remove(name)
    if wanted:
        raise ValueError(f"missing code in this checkout: {sorted(wanted)}")
    return "\n\n\n".join(picked) + "\n"


def subset(module, names, imports):
    source = (CODE / (module + ".py")).read_text(encoding="utf-8")
    return (
        f'"""Inference subset of climb/{module}.py from the 73M pilot."""\n'
        + imports.strip()
        + "\n\n\n"
        + extract(source, names.split())
    )


def assets():
    parts = {
        p.relative_to(CODE.parent).as_posix(): p.read_bytes()
        for p in (
            CODE.parent / "config.py",
            CODE.parent / "model.py",
            CODE.parent / "LICENSE",
            CODE / "architecture.py",
            CODE / "decode.py",
        )
    }
    pieces = {
        "climb/__init__.py": "",
        "climb/choices.py": subset(
            "choices",
            "tokenize_option collate selected_logits log_likelihoods batches",
            "import numpy as np\nimport torch\nimport torch.nn.functional as F",
        ),
        "climb/math_eval.py": subset("math_eval", "SUFFIX chat_prompt", ""),
        "climb/runtime.py": subset("runtime", "nparams", ""),
        "climb/fetch.py": subset("fetch", "digest", "import hashlib\nimport os"),
        "climb/portable.py": subset(
            "portable",
            "VERSION MODEL_KEYS read_weights load_bundle rank_options rank generate",
            """
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

from climb.architecture import PAIR_SCHEME, SLOTS, WIDTH, PilotConfig, architecture
from climb.decode import Decoder
from climb.fetch import digest
from climb.math_eval import chat_prompt
from climb.runtime import nparams
""",
        ),
        "run.py": RUN,
    }
    for name, source in pieces.items():
        compile(source, name, "exec")
        parts[name] = source.encode()
    return parts


RUN = '''"""Generate text or compare possible answers using the local weights."""
import argparse
from pathlib import Path

from climb.portable import generate, rank


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    kind=parser.add_mutually_exclusive_group()
    kind.add_argument("--math",action="store_true")
    kind.add_argument("--choices",nargs="+")
    parser.add_argument("--support")
    parser.add_argument("--tokens",type=int,default=128)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args=parser.parse_args()
    folder=Path(__file__).resolve().parent/"weights"
    if args.choices:
        rank(folder,args.prompt,args.choices,args.support,args.device)
    elif args.support is not None:
        parser.error("use --support with --choices")
    else:
        generate(folder,args.prompt,args.math,args.tokens,args.device)


if __name__=="__main__":
    main()
'''


def archive(folder, target):
    from importlib.metadata import version

    folder = Path(folder)
    meta = json.loads((folder / "bundle.json").read_text())
    name = meta["name"]
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]+", name) or folder.name != name:
        raise ValueError("unexpected model name")
    if target.exists():
        raise FileExistsError(target)
    if any((folder / file).is_symlink() for file in ASSETS):
        raise ValueError("expected local model files")
    model, tok = load_bundle(folder)
    del model, tok
    rows = assets()
    deps = "\n".join(key + "==" + version(key).split("+")[0] for key in DEPS) + "\n"
    rows["requirements.txt"] = deps.encode()
    rows["README.md"] = guide(meta).encode()
    hashes = {file: hashlib.sha256(value).hexdigest() for file, value in rows.items()}
    paths = {"weights/" + f: folder / f for f in ASSETS}
    hashes.update({k: digest(path) for k, path in paths.items()})
    if (
        hashes["weights/model.safetensors"] != meta["weights_sha256"]
        or hashes["weights/tokenizer.json"] != meta["tokenizer_sha256"]
    ):
        raise ValueError("export changed")
    rows["SHA256SUMS"] = "".join(f"{sha}  {file}\n" for file, sha in sorted(hashes.items())).encode()
    target.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / "kit.zip"
        with ZipFile(staged, "x", compression=ZIP_STORED) as writer:
            for f in sorted([*rows, *paths]):
                info = ZipInfo(name + "/" + f)
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                if f in paths:
                    with paths[f].open("rb") as src, writer.open(info, "w") as dst:
                        shutil.copyfileobj(src, dst, length=1 << 20)
                else:
                    writer.writestr(info, rows[f])
        with ZipFile(staged) as reader:
            for f, expected in hashes.items():
                with reader.open(name + "/" + f) as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                        raise ValueError(f"archive mismatch in {f}")
        staged.rename(target)
    return digest(target)


def guide(meta):
    checkpoint = meta.get("checkpoint", {})
    stage = checkpoint.get("stage")
    steps = checkpoint.get("step", 0)
    sides = {
        "pretrain": f"This is a base model without task training. Its last pretraining stage ran for {steps:,} updates. Try a sentence beginning or a few possible endings.",
        "science": f"The last stage trained the model to rank answers to science questions for {steps:,} updates. Try scoring the same choices with and without supporting text.",
        "math": f"The last stage trained the model on worked solutions for {steps:,} updates. Use the math prompt for short word problems.",
        "rloo": f"The last stage used {steps:,} scheduled policy updates on sampled math answers. Use the math prompt for short word problems.",
        "blend": "This checkpoint combines two updates to a shared parent in one set of weights. It needs only one forward pass per token. Try the math prompt for short word problems and option ranking for science questions.",
    }
    usage = sides.get(stage, "Try a sentence beginning or a choice question.")
    example = ""
    limit = ""
    if stage in ("math", "rloo", "blend", "preference", "rejection"):
        example = 'python run.py "A shop had 54 pencils and sold 16. How many pencils remain?" --math\n'
        limit = " For the math evaluation budget use `--tokens 512`."
    return f"""# {meta["name"]}

This archive contains a single experimental language model with {meta["parameters"]:,} parameters.
Its weights are FP32 safetensors. It can make arithmetic errors, repeat itself and give confidently incorrect answers.

{usage}

## Running it locally

Extract the archive. Open a terminal inside the extracted model directory.
We used Python 3.12. Install the versions in requirements.txt in a clean environment. If you have
a compatible PyTorch build already, you can install the three other requirements separately.
The following examples work without an account or internet connection after installation.

```sh
{example}python run.py "Which instrument measures temperature?" --choices "a thermometer" "a compass" "a ruler"
python run.py "Which material did Mina use for the roof?" --choices glass tin cedar --support "Mina built a stone wall and used cedar for the roof."
python run.py "A telescope works by" --tokens 32
```

The default device is CPU. Add `--device cuda` for BF16 inference on a compatible GPU.
The default generation budget is 128 tokens.{limit}
Generation is greedy. Combined prompt and generation must fit in {meta["model"]["max_seq_len"]:,} tokens.
Option scoring shows both the total log likelihood and the score per character. The development
evaluations used different prompts and scoring rules by task. CPU scores can differ from GPU scores.

## Files and lineage

[Training code and experiment notes](https://github.com/lihaoxin2020/Superintelligence-1/tree/climb/73m-pilot/climb) · [Upstream project](https://github.com/CyberTofue/Superintelligence-1).
The bundled code includes a modified model implementation and an inference subset of the fork.
See LICENSE for the upstream code license. The [tokenizer](https://huggingface.co/plasmova/Superintelligence-1/tree/ba4ae3a5e9423f31fd2fe5d1c654ce124374acce)
and trained weights have separate provenance. This local research export makes no grant for redistribution.

The original model and tokenizer digests are in weights/bundle.json. To check the extracted files on Linux run
`sha256sum -c SHA256SUMS` before inference. The loader checks both model and tokenizer hashes.
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("target", type=Path)
    opt = parser.parse_args()
    if opt.target.suffix.lower() != ".zip":
        parser.error("use a .zip destination")
    print(opt.target, archive(opt.folder, opt.target))
