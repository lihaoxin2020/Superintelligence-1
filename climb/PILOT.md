# The 500M-token pilot on one RTX 4090

Here is the short route through our most useful data experiment. Train a 72,903,699-parameter language model from scratch for exactly 500 million input positions. Then, for a second run of the same size, change how the loader allocates those positions.

| Run | How the sampler spends its budget | Text loss | Science dev | Time on our 4090 |
|---|---|---:|---:|---:|
| A02 | Pick a source, read an entire document | 2.69264 | 44.77% | 58.4 min |
| B02 | Enforce a token count for every source in each phase | 2.59304 | 46.04% | 57.0 min |

Each row trains a separate network. Doing both costs one billion positions. Times include scheduled validation and checkpoint writes. They exclude preparing the data and running science evaluation. The language loss is an equal mean over four domains. The difference here is a 9.5% drop in their geometric mean perplexity. In our paired bootstrap the mean loss dropped by 0.0996 nats (95% interval 0.0957 to 0.1034). Science rose by 1.27 percentage points (−0.60 to +3.16). These intervals measure sampling uncertainty over held-out items within this initialization.

We use our second initialization here because both models used exactly the same execution settings from step one. The first baseline changed its microbatch and optimizer execution after step 500. See the [full log of methods](README.md) for that path, the [pretraining plan](PROTOCOL.md) for the original decision rules and the [downstream plan](DOWNSTREAM.md) for comparisons with the released weights.

## Prepare the environment

Use an x86-64 Linux or WSL2 environment with a CUDA 13 capable driver, Python 3.12, Git, uv, a C++ toolchain and a free 24 GiB card. Keep the data on the Linux filesystem. Start with an unused directory for `SI_ROOT`. We used a single GPU and logged training and evaluation to Weights & Biases.

```bash
git clone --branch climb/73m-pilot https://github.com/lihaoxin2020/Superintelligence-1.git
cd Superintelligence-1
export SI_ROOT="$HOME/si1-pilot"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=4
export TOKENIZERS_PARALLELISM=false WANDB_PROJECT=sub100m-climb
uv venv "$SI_ROOT/venv" --python 3.12
source "$SI_ROOT/venv/bin/activate"
uv pip install -r climb/requirements.lock
wandb login
```

The token files come from pinned [dataset snapshots](sources.json) and bounded local pools. Data suppliers' terms apply separately. The published model supplies a tokenizer compatibility check and a reference measurement. Neither training run starts at its weights. Neither requires a hosted model.

## Pack and check the data

Both runs use the same 15 sources and nominal weights. In A those weights govern document draws. In B they specify fractions of the token budget. Each has a 350M-position first phase and a 150M-position second phase. The quota recipe needs more of the same FineWeb-Edu source, so we prepare a second pool from its remaining files. The audit checks reserved prompts in the packed training streams without scoring any official tests.

```bash
pools=(fineweb_edu finemath stackv2_edu cosmopedia arxiv pes2o algebraic code_reasoning nemotron_math nemotron_code nemotron_science wiki stackexchange openwebmath natural_reasoning)
python -m climb.fetch phi released wikitext gsm8k arc math sciq hellaswag winogrande piqa math500 "${pools[@]}"
python -m climb.prepare "${pools[@]}" fineweb_extra
python -m climb.mix baseline
python -m climb.mix quota
python -m climb.audit baseline quota
```

Compare the printed SHA-256 digests with the ones below from `$SI_ROOT/corpus`. Each file contains one extra token for the last label.

```text
9436fc3afaeac53560739b5857c0017b7644c646faf827a70ca20e06bd773dd0  baseline-500000000-1337/train.u16
a9e88613f57af79676236d13fea348630f0a0e09de36d8be40cce367818eed43  quota-500000000-1337/train.u16
```

## Train on a fixed budget

Use one shell and run these commands in order. The first command measures the release on the same held-out text. Each of the two training commands uses seed 7331 for the model, seed 1337 for the data and 16 sequences of 2,048 tokens per microbatch. Four microbatches give 131,072 positions per full update. Update 3,815 uses the last 91,392 real positions. Labels that cross documents or point to padding are ignored.

```bash
python -m climb.runtime
common=(--tokens 500000000 --seed 7331 --data-seed 1337 --micro 16 --dynamic-muon --lr 0.0006 --muon-lr 0.0006 --attn-res-blocks 0)
python -m climb.pretrain --name a02-si1-73m-500m --recipe baseline "${common[@]}"
python -m climb.pretrain --name b02-token-73m-500m --recipe quota "${common[@]}"
```

Watch the run links printed in the terminal. Local records and rolling checkpoints live in `$SI_ROOT/runs`. To stop cleanly, interrupt the trainer once and let it finish the update and save. To resume an interrupted run, repeat its training command with `--resume` using the same environment and arguments.

## Measure and verify

```bash
python -m climb.choices --source a02-si1-73m-500m --suite dev
python -m climb.choices --source b02-token-73m-500m --suite dev
python -m climb.paired text a02-si1-73m-500m b02-token-73m-500m
python -m climb.paired dev a02-si1-73m-500m-dev b02-token-73m-500m-dev
CUDA_VISIBLE_DEVICES='' python -m climb.verify --online a02-si1-73m-500m b02-token-73m-500m
CUDA_VISIBLE_DEVICES='' python -m climb.verify_eval --online a02-si1-73m-500m-dev b02-token-73m-500m-dev
CUDA_VISIBLE_DEVICES='' python -m climb.ledger --strict --weights
```

The paired commands resample the same text windows or questions on both sides. W&B can take a little time to serve the final history. If a completed history is still unavailable, retry the verification after synchronization. Our targets for matching data and cursor counts are exact. Final weights, timing and scores can vary with the numerical environment.

To try the quota model locally, export a separate copy. This checks every tensor and a forward pass against the saved model before installing the files in the export directory.

```bash
python -m climb.portable export b02-token-73m-500m --out "$SI_ROOT/exports"
python -m climb.portable generate "$SI_ROOT/exports/b02-token-73m-500m" "A telescope works by" --tokens 48
```

For the next experiment, keep the quota stream fixed and [tune the rates for AdamW and Muon](PROTOCOL.md#comparing-the-four-rate-settings). The [19-source run](README.md#holding-the-data-proportions-fixed-at-500m) changes the data, rates and residual path relative to A. Its full improvement cannot be assigned to any one of those changes.
