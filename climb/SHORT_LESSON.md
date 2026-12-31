# Five minutes of arithmetic training on the published model

You can try the most useful math lesson without pretraining a model or running a teacher. Start with the [published checkpoint](https://huggingface.co/plasmova/Superintelligence-1/tree/ba4ae3a5e9423f31fd2fe5d1c654ce124374acce). This fine-tunes all 72,903,699 parameters and makes a derivative. The original training already included 20 billion pretraining tokens, supervised examples and reinforcement learning. For a fresh start see the [500M baseline](PILOT.md) or [19-source model](ONE_RUN.md).

| Peak rate for the lesson | GSM8K dev, out of 512 | OpenMath dev, out of 1,024 | Mean text loss | Perplexity relative to release |
|---|---:|---:|---:|---:|
| Original model | 157 | 244 | 2.70411 | 1.00× |
| 0.00005 | 190 | 400 | 2.97914 | 1.32× |
| 0.0002 | 209 | 445 | 4.51008 | 6.09× |

On a single RTX 4090 each fit used about five minutes **in training steps** and a peak of 7.45 GiB of allocated memory. Downloads, data preparation, evaluation and tracker checks take additional time. Both rows use the same public training inputs and random seed. Higher perplexity indicates worse predictions on ordinary text. Start with the smaller rate for a model you also want to use for other tasks. The larger rate produced the better math specialist.

These are development scores. The original model may have seen the GSM8K prompts, which come from the training split. We held those problems out of our own math supervision. Neither set measures official test performance.

## Prepare the data once

Follow [the environment setup](PILOT.md#prepare-the-environment) through `wandb login` with a fresh `SI_ROOT`. From the repository root in Bash run the following commands. The raw files total about 8 GB. Rebuilding and checking the inputs from an existing local copy took 16 minutes and 40 seconds on our machine. Each source retains its own terms. The four text datasets supply validation examples and the training data filter. We build one OpenMath pool to reproduce the exact boundary for the 1,024 reserved questions. No pretraining job is needed.

```bash
set -euo pipefail
python -m climb.fetch phi released wikitext gsm8k arc math sciq hellaswag winogrande \
  piqa math500 fineweb_edu finemath stackv2_edu openmath2 math_sft
(
  export CUDA_VISIBLE_DEVICES=''
  python -m climb.prepare openmath2
  python -m climb.instruction
  python -m climb.math_proxy --check
  python -m climb.equations
  python -m climb.math_extra --fetch
  python -m climb.rewrite_traces
  python -m climb.check_math
  python -m climb.near_math
  python -m climb.practice scan --fetch --workers 2
  python -m climb.practice select
  python -m climb.practice_build
  python -m climb.practice_build --verify
)
```

The TinyGSM scan uses [shards 0, 4, 8 and 12](tinygsm.json) and only parses a restricted set of arithmetic expressions. It never executes source programs. We select 262,144 distinct question templates. The other 45,245 training examples are 6,961 original GSM8K problems used twice, 8,078 problems with agreeing answers and 23,245 rewrites. We check the arithmetic in the compact traces. Passing a calculation check does not guarantee the word problem has been solved correctly.

Check the starting checkpoint, OpenMath evaluation set and four packed token files before training. All six hashes below matched a clean rebuild. The full manifests also contain the Git revision used to create them, so their own hashes can change across commits.

```bash
(
  cd "$SI_ROOT"
  sha256sum --check - <<'DIGESTS'
fcd6b1c215338698a8710b24d96a8b96a451256d57b976d3bfe78f9cfc595708  raw/released/ba4ae3a5e9423f31fd2fe5d1c654ce124374acce/model.safetensors
dd9aa41a086320b6f443ef311cda62952ccbba5b3467e892245fa607976f394b  audit/openmath-proxy.json
ec55da8d76e82744f7790b01b184d246ed53d1eecd80317d8cbf735f2b237dfc  instructions/equations/tokens.u16
e93a2fa7d5e42dac9873f098fecd7e18fa9a4d7fc2fc40538dfe29d1ead2a8dc  instructions/agreed/tokens.u16
e3a20654d8f187443e64b61b28a4ba64b2378de98f154b5b09449cecf5aa5f6b  instructions/rephrased_equations/tokens.u16
cf887d1ae3d7c06d4a92e61eae97b779737d791795a841416d989333053c452e  practice/tiny_plain/tokens.u16
DIGESTS
)
```

## Train and evaluate

Leave the last line commented to run just the lower rate. Each run starts from the same original checkpoint. The sampling order and batch boundaries have digest `0872e1c2a25e32cee1c4ae066c0348a03535d1004be3d9d16e9ef79dcc83b127`. Each run has 3,594 optimizer steps, 37,700,067 input positions and 15,758,074 assistant labels.

```bash
export CUDA_VISIBLE_DEVICES=0 PYTORCH_ALLOC_CONF=expandable_segments:True
python -m climb.math_eval --source released --suite dev
python -m climb.math_eval --source released --suite proxy
train_public_math() {
  local run="$1" peak="$2"
  python -m climb.fit --name "$run" --method math --source released --lr "$peak" \
    --pools 'equations*2,agreed,rephrased_equations,tiny_plain' \
    --loss-kernel --save-every 2000 --record-order --flat-fit
  python -m climb.math_eval --source "$run" --suite dev
  python -m climb.math_eval --source "$run" --suite proxy
  python -m climb.paired text released "$run"
}
train_public_math r-practice-low 0.00005
# train_public_math r-practice 0.0002
```

## Check the run and try an answer

Wait for W&B to finish indexing the runs. The first two commands after the exports check every step and re-score the answers. The paired comparisons use the same questions for both models. You can substitute `r-practice` for the run name below if you did both fits.

```bash
export CUDA_VISIBLE_DEVICES=''
run=r-practice-low
python -m climb.verify --online "$run"
python -m climb.verify_eval --online released-math-dev released-math-proxy "$run-math-dev" "$run-math-proxy"
python -m climb.paired mathdev released-math-dev "$run-math-dev"
python -m climb.paired mathproxy released-math-proxy "$run-math-proxy"
python -m climb.portable export "$run" --out "$SI_ROOT/exports"
python -m climb.portable generate "$SI_ROOT/exports/$run" \
  'On Monday Jo packed 9 boxes of 8 jars each. Five jars broke in transit. How many unbroken jars arrived?' \
  --math --tokens 128
python -m climb.standalone "$SI_ROOT/exports/$run" "$SI_ROOT/exports/$run.zip"
```

The last command makes a local archive with FP32 weights, tokenizer, CPU inference code and checksums. The made-up example above checks that generation works. It contributes to neither score.

For the full comparison see the [matched practice plan](DOWNSTREAM.md#how-much-of-the-arithmetic-gain-requires-pretraining). This short path replays the unfiltered scores. The broader study also reports a sensitivity check excluding prompts close to examples in other training pools. The sets of flags can differ when those other pools are absent.
