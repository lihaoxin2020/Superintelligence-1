# Reproduce the arithmetic comparison

How many different questions should a 73M model see? This is the shortest path through our experiment with a fixed number of training examples. Start all three fits from one identical pretrained checkpoint. Use the original math problems four times, change one quantity in some copies, or spend the same number of examples on distinct problems. A fourth, smaller fit gives the cost of stopping after one copy.

This path uses publicly available inputs. It needs neither a hosted teacher nor our generated word problems. The training inputs stay separate from the development prompts. The results here are for development only. No official task scores or test outputs are required.

## Prepare a fresh working directory

Use the [pilot environment](PILOT.md), through `wandb login`. Start at the repository root. Use a fresh `SI_ROOT` or skip stages whose inputs and outputs you have already verified. Commands below use Bash on Linux or WSL2. Keep the working data on a local Linux filesystem.

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
python -m climb.fetch
python -m climb.prepare fineweb_edu finemath stackv2_edu openmath2
python -m climb.instruction
python -m climb.math_proxy --check
python -m climb.expand --fetch --workers 4
python -m climb.long_mix --tokens 2500000000
```

The initial OpenMath pool sets the boundary for the 1,024-question proxy. The original three shorter pretraining runs are unnecessary for this experiment. The larger packer uses its own pools. It checks the packed tokens for protected questions. The model uses 2,500,000,000 input positions and one additional token supplies the last label.

## Train the parent once

```bash
echo "cb0610968df1cf77951cb924d6c1d4af284912224c49ee85824cf2d58ec611f6  $SI_ROOT/corpus/extended-2500000000-1337/train.u16" | sha256sum --check -
base=h01-mix-73m-2500m
python -m climb.pretrain --name "$base" --tokens 2500000000 --recipe extended --group scale \
  --micro 16 --dynamic-muon --pack-projections --save-every 500 --eval-every 1000 \
  --lr 0.0048 --muon-lr 0.0024 --attn-res-blocks 5 --route-kernel \
  --snapshot-step 4000 --snapshot-step 8000 --snapshot-step 13000 --snapshot-step 17000 --cooldown 0.1
```

The four intermediate snapshots support separate analyses and take extra disk space. Our H01 model had 72,945,683 parameters. The run took about five and a half hours on one RTX 4090. Small numerical differences may accumulate even with matching data, seeds and code.

## Build the questions

Generate the compact traces and verify the intermediate arithmetic. The [initial TinyGSM shards](tinygsm.json), numbered 0, 4, 8 and 12, yield the shared 262,144 questions. The other thirteen contribute 786,432 more. Use the same held-out question identities throughout.

```bash
(
  export CUDA_VISIBLE_DEVICES=''
  python -m climb.verify --online "$base"
  python -m climb.equations
  python -m climb.math_extra --fetch
  python -m climb.rewrite_traces
  python -m climb.check_math
  python -m climb.near_math
  python -m climb.practice scan --fetch --workers 2
  python -m climb.practice select
  python -m climb.practice_build
  python -m climb.practice_build --verify
  python -m climb.practice scan --extra --fetch --workers 2
  python -m climb.practice_build --extra
  python -m climb.practice_build --extra --verify
  python -m climb.number_build
  python -m climb.number_build --verify
  python -m climb.number_match plain
)
```

The scripts parse a restricted set of arithmetic assignments and never execute a source program. A valid expression can still give a wrong solution to the word problem. The two writing styles are alternative completions for the same questions. We used plain arithmetic in the larger comparison. The original fixed-budget selection is described in [the protocol](DOWNSTREAM.md#fresh-arithmetic-problems-or-repeated-examples).

## Run four independent fits

The common part of the lesson consists of 6,961 original GSM8K training examples used twice, 8,078 problems with agreement on the answer, and 23,245 reworded problems. Four copies of this common part accompany each larger run. The numerical intervention changes 366,716 copies after filtering. It preserves prompt and answer lengths for every example.

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True
base=h01-mix-73m-2500m
common='equations*8,agreed*4,rephrased_equations*4'
run_arithmetic_trial() {
  local name="$1" pools="$2"
  python -m climb.fit --name "$name" --method math --source "$base" --lr 0.0002 \
    --pools "$pools" --loss-kernel --save-every 2000 --record-order --flat-fit --route-kernel
  python -m climb.math_eval --source "$name" --suite dev
  python -m climb.math_eval --source "$name" --suite proxy
  python -m climb.paired text "$base" "$name"
}
run_arithmetic_trial h-tiny-plain 'equations*2,agreed,rephrased_equations,tiny_plain'
run_arithmetic_trial h-tiny-repeat "$common,tiny_plain*4"
run_arithmetic_trial h-tiny-fresh "$common,tiny_plain,tiny_more_plain"
run_arithmetic_trial h-tiny-numbers "$common,tiny_plain,tiny_number1_plain,tiny_number2_plain,tiny_number3_plain"
```

| Training run | Examples | Updates | Positions | Predicted labels |
|---|---:|---:|---:|---:|
| h-tiny-plain | 307,389 | 3,594 | 37,700,067 | 15,758,074 |
| h-tiny-repeat | 1,229,556 | 14,364 | 150,800,268 | 63,032,296 |
| h-tiny-fresh | 1,229,556 | 14,387 | 151,495,572 | 63,194,383 |
| h-tiny-numbers | 1,229,556 | 14,364 | 150,800,268 | 63,032,296 |

## Check the comparison

Allow the W&B histories to finish indexing before verifying them. The checks below read completed files. They perform no further training.

```bash
(
  export CUDA_VISIBLE_DEVICES=''
  for name in h-tiny-plain h-tiny-repeat h-tiny-fresh h-tiny-numbers
  do
    python -m climb.verify --online "$name"
    python -m climb.verify_eval --online "$name-math-dev" "$name-math-proxy"
  done
  python -m climb.number_match plain --completed
  for name in h-tiny-fresh h-tiny-numbers
  do
    python -m climb.paired mathdev h-tiny-repeat-math-dev "$name-math-dev"
    python -m climb.paired mathproxy h-tiny-repeat-math-proxy "$name-math-proxy"
  done
)
```

The repeated and changed-number sets should agree on all 14,364 batch layouts, token counts, label boundaries and learning rates. The source identifiers differ, so their order digests differ. The combined layout digest in `audit/numbers-matched.json` should be `28e1c68af2ddc93c5adab4149a41c55699119bfadf6e874bad7d4e0669c636cc`.

The two accuracy comparisons use every development question. The optional [similarity exclusions](README.md#checking-for-similar-math-questions) use the union across all prepared math pools. Building only the data here leaves out unrelated pools from the larger study, so filtered counts can differ. Check text loss alongside accuracy before using a specialist for general language tasks.
