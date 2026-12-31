# Train the 19-source model in one 500M run

This is the route to K01, our strongest four-domain text result in the initial 500M search. It takes **one fresh initialization**. It is a base language model, so try a short continuation or a multiple-choice prompt. We used the published Superintelligence-1 tokenizer. All 72,945,683 parameters were trained from scratch on one RTX 4090.

| Run | What changed from the preceding row | Mean text loss | Science dev |
|---|---|---:|---:|
| A01 | Original document sampler | 2.69864 | 45.03% |
| B01 | Enforce token quotas | 2.58665 | 46.30% |
| G08 | Raise AdamW and Muon rates separately | 2.54154 | 48.38% |
| G09 | Five-block attention residuals with fused execution | 2.51754 | 46.73% |
| K01 | Switch to the 19-source mixture | 2.49029 | 48.63% |

Each row trained a separate model on 500 million input positions. These are the first runs with model and data seed 1337. To reproduce K01, **skip the first four runs**. To measure the effect of a change, train its control too. The [original pilot](PILOT.md) isolates the sampler, and the [optimizer comparison](README.md#longer-training-and-the-short-optimizer-screen) covers the two intermediate recipes.

## Prepare the input

Follow [environment setup](PILOT.md#prepare-the-environment) through `wandb login`. Use Bash from the repository root with a fresh `SI_ROOT` on Linux or WSL2. Leave room for the pinned source files, Python environment, 19 token pools, compiled kernels and checkpoints. The original pools for the long experiment were larger than we needed at 500M. Reusing their exact sizes preserves the document sample.

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
python -m climb.fetch
python -m climb.prepare openmath2
python -m climb.math_proxy
python -m climb.expand --fetch --workers 4
python -m climb.long_mix --tokens 500000000
echo "6b4379f31640af0f17fa3e247843f5ca6b1071af3ce4b3bf049698ab311ad6bd  $SI_ROOT/corpus/extended-500000000-1337/train.u16" | sha256sum --check -
```

The first preparation step also creates four text validation files. The OpenMath pool fixes a boundary for picking 1,024 development questions. The expanded pools screen out protected prompts. The packer enforces [source quotas](long_mix.py) in two phases, with 288,174 documents in the first 350M positions and 164,456 in the last 150M. It checks for overlap before training. No additional teacher data or earlier checkpoints are needed.

## Train and check the result

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True,per_process_memory_fraction:0.89
model=k01-mix-73m-500m
python -m climb.pretrain --name "$model" --tokens 500000000 --recipe extended --group scale \
  --micro 16 --dynamic-muon --pack-projections --save-every 250 --eval-every 500 \
  --lr 0.0048 --muon-lr 0.0024 --attn-res-blocks 5 --route-kernel --cooldown 0.1
python -m climb.choices --source "$model" --suite dev
python -m climb.paired text released "$model"
CUDA_VISIBLE_DEVICES='' python -m climb.verify --online "$model"
CUDA_VISIBLE_DEVICES='' python -m climb.verify_eval --online "$model-dev"
```

Training took 67.1 minutes including validation and checkpoint writes. Data preparation and the separate evaluations take additional time. We measured 18.34 GiB of peak allocated tensors. Driver memory and allocator reserves can make the board total larger. We used 16 sequences of length 2,048 and four accumulation steps. The final update was partial. We counted **3,815 updates and 499,547,370 valid labels**. To resume after an interruption, repeat the pretraining command with `--resume`. If W&B has yet to index the final steps, repeat only the verification commands once the history is available.

Expect small numerical differences. We measured 3.36521 nats per label on WikiText, 3.14737 on FineWeb-Edu, 2.27409 on FineMath and 1.17448 on Stack V2 Edu. The mean weights each source equally. The reference in the paired command already has 20 billion pretraining positions and task training. Use it to compare the resulting models. Use G09 to measure what the data change did at a fixed budget.

The new data cut geometric mean perplexity by 2.69% relative to G09. Loss fell on both prose sets and math. On code it rose from 1.16830 to 1.17448. The science difference was +1.90 points, with a paired 95% interval from −0.12 to +3.92 points over questions. These were development measurements used in our research.

## Try the model on CPU

```bash
python -m climb.portable export "$model" --out "$SI_ROOT/exports"
python -m climb.portable rank "$SI_ROOT/exports/$model" "Which instrument measures temperature?" "a thermometer" "a compass" "a ruler"
python -m climb.portable generate "$SI_ROOT/exports/$model" "A telescope works by" --tokens 32
python -m climb.standalone "$SI_ROOT/exports/$model" "$SI_ROOT/exports/$model.zip"
```

The final archive includes a tokenizer, tied FP32 weights, inference code and digests. It can run offline once its dependencies are installed. For chat-style word problems, start with the [arithmetic practice experiment](ARITHMETIC.md). Treat those examples and labels as additional training outside the 500M budget.

## Add arithmetic practice

For an optional [practice budget comparison](DOWNSTREAM.md#more-pretraining-or-more-arithmetic), use [the public arithmetic inputs](ARITHMETIC.md#build-the-questions). Before building those inputs, run `python -m climb.instruction` and `python -m climb.math_proxy --check` once after the pretraining data are ready. The original and additional practice pools are sufficient. Skip the three number substitution commands. The following two fits both start from the same K01 weights.

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True
python -m climb.fit --name k01-practice --method math --source k01-mix-73m-500m --lr 0.0002 \
  --pools 'equations*2,agreed,rephrased_equations,tiny_plain' \
  --loss-kernel --save-every 2000 --record-order --flat-fit --route-kernel
python -m climb.fit --name k01-practice-fresh --method math --source k01-mix-73m-500m --lr 0.0002 \
  --pools 'equations*8,agreed*4,rephrased_equations*4,tiny_plain,tiny_more_plain' \
  --loss-kernel --save-every 2000 --record-order --flat-fit --route-kernel
for fit in k01-practice k01-practice-fresh
do
  python -m climb.math_eval --source "$fit" --suite dev
  python -m climb.math_eval --source "$fit" --suite proxy
  python -m climb.paired text k01-mix-73m-500m "$fit"
  CUDA_VISIBLE_DEVICES='' python -m climb.verify --online "$fit"
  CUDA_VISIBLE_DEVICES='' python -m climb.verify_eval --online "$fit-math-dev" "$fit-math-proxy"
done
```

The shorter lesson used about six minutes of training steps on the same architecture. The longer one used about 23. The costs add if you train both. To compare with a longer pretraining budget, also train H01 and its two [matching arithmetic lessons](ARITHMETIC.md#run-four-independent-fits) named `h-tiny-plain` and `h-tiny-fresh`. Prepare the same text measurements and verify their training and development histories. Run `CUDA_VISIBLE_DEVICES='' python -m climb.time_trade` for the paired comparisons and cost table. The similar-prompt exclusions depend on the prepared pools as described in that guide.
