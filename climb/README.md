# Climbing below 100M

A single-GPU pretraining experiment built on [Superintelligence-1 at cd0e9bb](https://github.com/CyberTofue/Superintelligence-1/tree/cd0e9bb6bffad345aae6ae4706d60a5a46ff9880). The original entry points are preserved. Follow the [two-run 500M pilot](PILOT.md) for the exact commands, expected stream hashes and measurements. For the longer scratch run and the supervised fits on repeated, numerically changed and distinct questions, use the [arithmetic comparison](ARITHMETIC.md). The upstream main.py launches the larger multi-stage pipeline.

To run the strongest text recipe from the first 500M search directly, follow [one 19-source run on the 4090](ONE_RUN.md). It starts from random weights and includes development evaluation and an offline CPU export.

To run one math lesson on the published checkpoint, use the [short practice guide](SHORT_LESSON.md). It uses TinyGSM shards 0, 4, 8 and 12, avoids a pretraining run and takes about five minutes of training steps after preparing the data.

## Target

Match the 72,903,699-parameter released v1.1.0 architecture, including tied Phi-3 embeddings and ordinary residuals (attn_res_blocks=0). Train fresh weights with 500,000,000 input positions on one CUDA GPU. Compare development loss at fixed parameter and token counts. The 20B-token post-trained release is a separate reference. Training and evaluation examples stay local.

| Setting | Pilot |
|---|---|
| Context | 2,048 tokens |
| Batch | 64 sequences per update. A began at 8 × 8 and resumed at 16 × 4. B and C use 16 × 4 throughout. |
| Updates | 3,814 full, then 91,392 real positions in one partial update |
| Optimizers | Upstream NorMuon / Polar Switch and fused AdamW |
| Learning rate | 0.0006, 100 warmup updates, 10% cooldown, floor 0.00006 |
| Precision | BF16 autocast, FP32 master parameters |
| Sampling | 350M / 150M across two phases |
| Validation | WikiText-103 validation and withheld FineWeb-Edu, FineMath and Stack V2 Edu samples |
| Telemetry | Local JSONL plus W&B, separate run IDs |

A training position counts once even when the input is an end-of-document token. Labels across boundaries and all final padding are ignored. The loss is averaged over valid labels across the entire update. The data loader keeps the exact position for restart. CUDA reductions can introduce small numerical differences.

## Reproduction

Use x86-64 Linux or WSL2 with glibc 2.28 or later, Python 3.12, a CUDA 13 capable NVIDIA driver and uv. Run the commands from the repository root. Keep the cache on a local Linux filesystem. Allow at least 35 GiB free for downloads, the environment, tokenized pools and checkpoints. The environment variable SI_ROOT defaults to the directory below. Set WANDB_ENTITY to select a team if needed.

```bash
export SI_ROOT="$HOME/si1-climb"
export OMP_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=4
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false
uv venv "$SI_ROOT/venv" --python 3.12
source "$SI_ROOT/venv/bin/activate"
uv pip install -r climb/requirements.lock
python -m pytest -q tests
wandb login
python -m climb.fetch
python -m climb.prepare fineweb_edu finemath stackv2_edu cosmopedia arxiv pes2o algebraic code_reasoning nemotron_math nemotron_code nemotron_science wiki stackexchange openwebmath natural_reasoning
python -m climb.mix baseline
python -m climb.runtime
python -m climb.pretrain --name a01-si1-73m-500m --recipe baseline
```

Use a unique name for each run. Add `--resume` to restore the latest step from its own directory. An interrupt requests a checkpoint after the current optimizer update. The default save interval is 250 updates. If memory is tight use `--micro 4` for a new run. Check the W&B run URL printed at startup. The reference module logs a distinct evaluation run. The command above runs to completion. To reproduce the pause and throughput comparison in A, add `--stop-after 500` to the initial pretraining command and use the replay and resume commands below. For a fresh, uninterrupted run with the fastest tested optimizer on this machine, use `--micro 16 --dynamic-muon`.

## Interpreting the comparison

* This is a scaled independent baseline. It follows the source-level document probabilities in data.py using pinned files and deduplicated bounded pools. It cannot recover the original data order or the private training history.
* Dataset revisions, files and optional byte limits are recorded in sources.json. Each source retains its own license. Large JSON data are read in bounded prefixes, so ordering in those files can bias small pilots.
* The overlap screen uses normalized, non-overlapping 13-word anchors from reserved documents and benchmark prompts plus their trailing anchors. Short questions of at least 24 characters are matched as a whole. This is conservative around boilerplate and cannot catch all paraphrases.
* Only one immutable input stream is read by a training job. The data manifest records source counts by phase and a digest. A source running out is an error. The training command rejects a changed stream on resume.
* Every validation point uses the same first 128 packed 2,048-token windows per domain. The primary metric is the arithmetic mean of the four per-domain natural-log losses. It is a development diagnostic. Reference checkpoint exposure to these sources during its original training is unknown.
* Checkpoint files stay in SI_ROOT/runs, outside Git. W&B receives configuration, scalar metrics and system statistics. No weights, tokens, or source code are uploaded by the logger.

### Data comparisons

Read [the protocol](PROTOCOL.md) for the selection criteria, interpretation and held-out tasks. After baseline preparation, use the following commands to build the alternative streams. These include all local generator code. The YCRC job is an optional connectivity check and its output is not used in any stream.

```bash
python -m climb.prepare fineweb_extra
python -m climb.mix quota
python -m climb.prepare fineweb_dedup finemath4 cosmo2 openmath2 procedural
python -m climb.mix curated
python -m climb.clean_c
python -m climb.pretrain --name b01-token-73m-500m --recipe quota --micro 16 --dynamic-muon --snapshot-step 2500
python -m climb.pretrain --name c01-curated-73m-500m --recipe curated-clean --micro 16 --dynamic-muon --snapshot-step 2500
```

The curated parent contained four GSM8K development questions in one 32,616-token FineMath 4+ document. The clean_c command substitutes an unused document from the same pool, trimmed to exactly that length with one terminal EOS. This preserves every position outside the replaced span, plus the full label count, source totals, and ordering of the other documents. Use the cleaned stream for training. For a more conservative secondary analysis, retain the original four item exclusions across all models with `python -m climb.paired mathdev <left> <right> --clean` after the proxy scan.

Quotas count input positions including EOS. The 24 exercise types use integer constructions with arithmetic checks. The generator excludes repeated question strings. Matching the final box to a dataset label in OpenMathInstruct-2 does not verify intermediate reasoning. The MATH-500 problems were already included in the protected MATH test sets. PIQA was added after preparation as a secondary check and was not included in the original overlap screen.

### Throughput measurement

With pretraining stopped at a checkpoint and enough unconsumed tokens, replay real optimizer updates at constant effective batch size. These commands start independent W&B jobs. They never write to the original checkpoint. The first four updates are excluded from timing and all measurements include mask generation, forward, backward, gradient clipping and both optimizer steps.

```bash
python -m climb.bench --name bench08 --source a01-si1-73m-500m --micro 8
python -m climb.bench --name bench16 --source a01-si1-73m-500m --micro 16
python -m climb.bench --name bench08g --source a01-si1-73m-500m --micro 8 --graph-muon
python -m climb.bench --name bench16g --source a01-si1-73m-500m --micro 16 --graph-muon
```

To capture the existing Muon update during the constant-rate portion of training, add `--graph-muon` to the benchmark or pretrain commands. This reuses the original implementation and keeps persistent gradient buffers. AdamW and the warmup and cooldown updates still run eagerly. Test with `SI_VERIFY_FULL=1 python -m pytest -q tests/test_throughput.py` on an idle CUDA device. The tests use identical supplied gradients for both optimizers. Independent training runs can differ slightly because of GPU reductions.

The first run paused after the 500th update, immediately following validation. The following command resumes that W&B ID with the same effective batch and saves both the pre-switch and cooldown snapshots. Repeat the snapshot flag for each desired update.

```bash
python -m climb.pretrain --name a01-si1-73m-500m --recipe baseline --resume --micro 16 --graph-muon --snapshot-step 2500 --snapshot-step 3500
```

W&B launch configuration remains the initial configuration. The per-update runtime metrics and restart JSON list later changes. Use `--micro 16 --dynamic-muon` for subsequent runs with standard residuals on this machine. A smaller microbatch is appropriate if another display workload occupies memory.

### Optional hosted arithmetic data

Only the data-generation jobs use a hosted LLM. They are unnecessary for A, B and C. On Bouchet, follow [YCRC's script guidance](https://docs.ycrc.yale.edu/ai/hosted-model-api/) and run with your own Slurm credentials. From a private working directory holding the two teacher files, submit `sbatch teacher.sbatch 48 6` for a pilot. Inspect the examples before increasing the count. The job resumes an existing examples.jsonl by ID. Keep different prompt versions in separate directories.

The model supplies stories and brief step descriptions for 32 integer programs. Python samples all quantities, computes every result and constructs the equations. A structural filter rejects invalid placeholders. Separate solver calls see two different numeric instances without the intended solution. A third call checks coherence and units. All calls use the same hosted model and can share biases. A passing example can still be ambiguous. Keep outputs local, hash the accepted sample and report exclusions. The model behind the service can change. Exact regeneration is not guaranteed.

### Downstream comparisons

```bash
python -m climb.audit baseline quota curated curated-clean
python -m climb.choices --source released --suite dev
python -m climb.choices --source a01-si1-73m-500m --suite dev
```

The audit reconciles document counts, token totals and ignored labels on disk. It also searches for exact token sequences of whole evaluation prompts, including short strings that may coincide by chance. It writes local match IDs, not prompts. Partial matches, altered whitespace and paraphrases can escape this secondary scan.

The default evaluation uses only development data. Use `--suite test` after selecting models, with the same settings for the released checkpoint and each contender. Results include the test splits of ARC-Easy, ARC-Challenge and SciQ plus the labeled validation splits of HellaSwag, WinoGrande and PIQA. PIQA is secondary. Each job writes answer IDs and scores locally and sends only aggregate metrics to W&B.

The local scorer follows the zero-shot completion conventions of the [EleutherAI harness](https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks). It is a separate implementation. It jointly tokenizes context plus continuation and projects only answer positions. Length normalization divides summed log likelihood by answer character count. SciQ includes the support passage. WinoGrande compares likelihoods of the same suffix given two ways to fill the blank. Scores use the first maximum on ties. GPU evaluations use BF16 model weights. Always compare models rerun by this scorer. The upstream JSON is a separate publication, not the source of local predictions.

### Math evaluation

```bash
python -m climb.math_eval --source released --suite dev
python -m climb.math_eval --source released --suite test
```

Use the same commands on a chat-trained contender. The development set is a fixed 512-example holdout from GSM8K train. It is excluded from our supervised fitting. The public checkpoint may have trained on it. The test command evaluates all GSM8K test and MATH-500 examples with one greedy response per problem, medium effort and a maximum of 512 new tokens. This follows the [release evaluation note](https://huggingface.co/plasmova/Superintelligence-1/blob/ba4ae3a5e9423f31fd2fe5d1c654ce124374acce/.eval_results/gsm8k.yaml) and the upstream GRPO evaluation prompt. The exact published harness, hardware and rounding are unknown. The upstream answer parser uses the last boxed answer or a hash-delimited answer, with limited mathematical normalization. Invalid completions count as incorrect.

The decoder caches K and V in the model dtype. The CUDA evaluation path uses BF16, left-padding masks, per-row positions, local attention windows and fixed capacity. CUDA graph replay handles one token at a time after prefill. Tests exercise unequal prompt lengths, cache reuse, local and global attention, both residual configurations, stop handling and the uncached reference forward pass. Outputs are retained locally for error analysis.

### Downstream experiments

Math and science adaptation are separate from pretraining. Each writes a new run directory. As an example, use the following commands for a completed scratch model. Use a different learning rate when initializing from already post-trained weights. The optional word-problem pool requires the hosted data job.

```bash
python -m climb.instruction
python -m climb.fit --method math --pools 'gsm*2,gsm_aug,math_aug' --source a01-si1-73m-500m --name a01-math --lr 0.0002
python -m climb.fit --method science --pools 'arc_easy,arc_challenge,sciq,obqa,qasc' --source a01-si1-73m-500m --name a01-science --lr 0.00005
```

To include the hosted data, run `python -m climb.instruction --stories /path/to/examples.jsonl` and add `,stories` to the math pool list. Core math data use the training portion of GSM8K and a separate OpenMathInstruct-2 shard. Exclude all normalized augmented questions present in the pretraining OpenMath shard. The loss includes assistant targets only. The last box must match the dataset label. This filter is not a proof of correctness.

Science adaptation uses labeled training splits. Candidate continuations are presented independently to the language model. The objective combines cross-entropy over raw and character-normalized answer likelihoods with positive-answer next-token likelihood. Each answer is scored without the other choices or its position. There is no additional classifier. The prefix is repeated for each choice, so processed tokens include repeated context. Development and test questions are excluded by normalized identity and the overlap guard. This is task-specific supervised adaptation. An evaluation with zero demonstrations after task-specific training is not evidence of general zero-shot transfer.

Use `--resume` with identical options for interrupted runs. Use `--epochs` and an explicit repetition count in the pool list to control reuse. Training includes every example in each specified pass. A full epoch ends at a natural example boundary and does not have a fixed token count. Labels and processed tokens are logged separately. All branches remain within the parameter budget and use the existing language modeling head.

### Paired comparisons and the offline report

```bash
python -m climb.sampling --replicates 256
python -m climb.paired text a01-si1-73m-500m b01-token-73m-500m
python -m climb.paired test released-test b01-token-73m-500m-test
python -m climb.paired test released-test b01-token-73m-500m-test --clean
python -m climb.report --out ../Climb-Notes
python -m climb.figures --out ../Climb-Notes/figures
```

Run comparisons after both models have been evaluated. The clean comparison uses the union of prompt IDs matched in all three 500M-token streams by the audit command. Deltas are candidate minus reference. Paired 95% bootstrap intervals resample contiguous 8,192-position blocks within each text domain or whole questions within each task. This measures sample uncertainty, not run-to-run variation. The sampler simulation uses random permutations of the observed lengths, ignores the handful of cross-source duplicates, and reports any exhausted replicates.

The report reads the local pretraining and evaluation journals. It creates progress.html with embedded data plus CSV exports. W&B URLs are included, so review these local files before sharing.

### Isolating the curriculum change

Pass `--snapshot-step 2500` during pretraining to preserve that checkpoint for the 500M pilot. For example, run `python -m climb.shift snapshot-b01-token-73m-500m-2500` after training. The snapshot uses hard links on the same Linux filesystem. Later saves replace the active checkpoint atomically. Frozen scoring samples 64 nonoverlapping blocks of 8 contexts per side from equal-width regions adjacent to the transition. Neither region has reached the model as of that snapshot. Both regions are training data. This diagnostic estimates a change in loss from changing inputs, separately from progress on fixed validation text.

### End-of-run checks

The following command audits the actual token file, per-update cursor, learning rates, valid labels, parameter count, finiteness of weights, held-out data hashes and final checkpoint receipt. It requires a completed pretraining run. With the online option, it reads every W&B training row from the server and compares the step, token count, label count, learning rate and training loss to the local log. Omit the flag for a local check.

```bash
python -m climb.verify --online a01-si1-73m-500m
```

The online verifier also summarizes the device metrics W&B collected. It counts only recorded observations, excluding gaps of more than 30 seconds and energy-counter resets from the measured graphics-card energy. Device memory includes the rest of the workstation’s graphics use. PyTorch tracks live training tensors separately. The report writes these measurements to `data/devices.csv`.

The JSON receipt under `$SI_ROOT/audit/runs` lists the code revision and batch size at each start or restart. Its training time includes compilation and optimizer updates. Wall time starts at the first recorded update, includes any profiling break, and ends at the final local metric before W&B finishes syncing.

### Document-order control

Shuffle the full packed baseline globally at document boundaries, preserving truncated documents, final padding policy and every source count. Each side is independently hashed after splitting at EOS. A sorted list of document digests preserves multiplicity when a document repeats.

```bash
python -m climb.order baseline
python -m climb.audit baseline-shuffled
python -m climb.pretrain --name f01-shuffled-73m-500m --recipe baseline-shuffled --micro 16 --dynamic-muon
python -m climb.paired text a01-si1-73m-500m f01-shuffled-73m-500m
```

The shuffled manifest has one phase. Its parent field retains the original phase-specific counts. The permutation control also supports quota and curated parents.

### Changing the rate during CUDA graph replay

A second implementation, `--dynamic-muon`, captures the rate-independent part of Muon after two eager updates. It keeps the per-matrix updates and cautious weight-decay masks alive and applies the final two PyTorch operations with the current learning rate outside the graph. AdamW stays eager. Run the full parity check and use a snapshot from the cooldown to compare this option to the original plateau-only implementation.

```bash
SI_VERIFY_FULL=1 python -m pytest -q tests/test_throughput.py
python -m climb.bench --source snapshot-a01-si1-73m-500m-3500 --name bench16cool --micro 16 --graph-muon --measure 24
python -m climb.bench --source snapshot-a01-si1-73m-500m-3500 --name bench16dynamic --micro 16 --dynamic-muon --measure 24
```

For a new run, create a snapshot with `--snapshot-step 3500`. Its name is `snapshot-<run-name>-3500`. The two graph switches are mutually exclusive. The dynamic version requires cautious weight decay and additional VRAM for the persistent tensors.

### Local inference bundles

These commands save FP32 weights once per tied tensor, a small model configuration, the pinned tokenizer and source digests. Export reads a local completed run, checks its digest, reloads every tensor and verifies exact CPU logits. It does not upload anything. Use the same checkout to load the files. The format is native to this fork, including its optional bigram lookup.

```bash
python -m climb.portable export a01-si1-73m-500m --out ../Climb-Notes/weights
python -m climb.portable generate ../Climb-Notes/weights/a01-si1-73m-500m 'The purpose of a telescope is' --tokens 64
```

For a chat-trained math checkpoint, add `--math` to wrap the prompt in the shared evaluation template. The default inference device is CPU. Optionally select `--device cuda` for BF16. A separate `latest.pt` in the run directory retains the training state.

W&B can briefly report a finished run before it indexes its last records. If the online check reports a missing tail, check again after the server has caught up.

### Second math development set

Generate and check the proxy after preparing the original three streams and math pools. The row identities are deterministic. A local receipt records the chosen indices and data hashes. Retain the original 24M-token OpenMath pool boundary for all models evaluated on this split.

```bash
python -m climb.math_proxy --check
python -m climb.math_eval --source released --suite proxy
python -m climb.math_eval --source my-math-fit --suite proxy
python -m climb.paired mathproxy released-math-proxy my-math-fit-math-proxy
```

### Sensitivity to shared passages

The primary four-domain loss includes all valid targets. To quantify the contribution from text that also occurs in the pilot streams, use the optional native scanner with g++ on little-endian Linux. The scanner confirms every candidate by comparing the actual tokens. The tests compare its masks against brute force, including overlapping and repeated passages and EOS boundaries.

```bash
python -m climb.spans --widths 32 64 16
python -m climb.sensitivity released a01-si1-73m-500m
```

Each threshold produces a common mask for both models. Exclude each target inside a contiguous matched passage of that length in any of the three pilot streams. Never match across EOS. Both the search and the mask are conservative about context boundaries within documents. A shared span can be boilerplate. This test says nothing about exposure in the original 20B-token run. Results and 8,192-position block bootstrap intervals are in `$SI_ROOT/audit/pairs`.

### Rebuilding from frozen inputs

The file `climb/fingerprints.json` pins the 68 raw file hashes, four held-out text streams, three parent streams, the cleaned curated stream and the shuffled baseline. After fetching the raw files, use `python -m climb.reproduce --rebuild --workers 5` to build and check the verification copy in an isolated temporary directory. Allow about 9 GiB of additional temporary space. The copy is discarded on exit. To check the existing corpus instead, run `python -m climb.reproduce` after building the data comparisons and the document-order control.

### Additional supervised data

After preparing the math development proxy, optionally run `python -m climb.math_extra --fetch`. The separate source manifest pins four additional [OpenMathInstruct-2](https://huggingface.co/datasets/nvidia/OpenMathInstruct-2) shards and the [MetaMathQA](https://huggingface.co/datasets/meta-math/MetaMathQA) file by revision and SHA-256. The resulting pools are optional downstream interventions only.

* `rephrased` contains at most four MetaMathQA rewrites per original GSM8K training question. The original question must be one of our permitted training items. Numeric mentions must match as a multiset. Both the intermediate final-answer marker and the final recorded answer must agree with the original label. This verifies consistency of those fields, not the meaning of every rewrite.
* `agreed` keeps the shortest eligible solution for an augmented GSM problem when at least two distinct texts share the same final answer in the extra OpenMath shards. Rows may share the same generator and reference answer.
* `supplement` has a single eligible solution per problem. It is kept separate. No prompt shape is shared between these three pools after replacing numbers and stripping punctuation.

The simple equation filter rejects contradictions in a subset of explicit two-operand equations. It cannot establish correctness of all reasoning. We exclude the full original OpenMath and supervised shards by question shape. A holdout remains a development set even if some public model previously saw it.

Run `python -m climb.check_math` after building the instruction pools. It scans the actual token files against the two development sets and the two official math tests. Full prompts and versions without the leading token are checked when at least eight tokens remain. This scan is in addition to normalized text anchors and can miss paraphrases. The program records only indices and digests in its audit output.

### Training on paired model answers

A separate optional experiment follows [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) and the positive likelihood term in [Iterative Reasoning Preference Optimization](https://arxiv.org/abs/2404.19733). The sampler uses only audited training prompts. It accepts a pair when one generated answer matches the label and a different answer misses it. Both must finish and contain a single box after the reasoning section. A contradiction caught by the simple arithmetic check disqualifies a positive. Among the eligible pairs, prefer the closest length match. Agreement on the final answer cannot establish that every intermediate step was sound.

```bash
python -m climb.preferences --name release-pairs --source released --pools gsm,agreed --groups 4096 --draws 4
CUDA_VISIBLE_DEVICES="" python -m climb.verify_pairs release-pairs --online
PYTORCH_ALLOC_CONF=expandable_segments:True python -m climb.fit --method preference --source released --pools release-pairs --name release-pref --lr 0.000005 --beta 0.1 --positive-weight 0.4
PYTORCH_ALLOC_CONF=expandable_segments:True python -m climb.fit --method rejection --source released --pools release-pairs --name release-positive --lr 0.000005
```

The verification step replays the source sampling and relabels all attempts in the local draw archive. It checks the accepted pairs in order, including the choice of length match, and compares the complete W&B history. The rejection-sampling control keeps the same prompt groups, batch order, updates and starting weights. It uses only the successful continuation from each pair and therefore consumes fewer positions. Both arms see the same correct answers. The comparison tests the additional value of a preference objective using the mistakes.

The continuation loss is a logistic preference loss on sequence log-probability differences relative to the frozen parent, plus a weighted next-token loss on the selected responses. Fitting checks both the source weight and pair file digests. W&B receives acceptance, format and answer outcome counts and numerical training metrics. Generated tokens stay local. The optimization uses a single frozen draw of training examples. Test-time generation uses one greedy completion per prompt.

### Larger offline pools

To prepare a longer run in isolation, run `CUDA_VISIBLE_DEVICES="" TOKENIZERS_PARALLELISM=false python -m climb.expand --fetch --workers 4` after creating the development proxy. The additional file names and SHA-256 hashes are pinned in `climb/extra_shards.json`. The larger document pools live under `$SI_ROOT/corpus/extended/pools`. They use stricter filters covering all original GSM8K questions, the reserved OpenMath proxy and the transfer tasks. These pools have no effect on A, B or C. A source's cap is an upper bound. Its final size is also limited by the pinned raw data.

### Combining downstream changes

The optional blend command forms a single FP32 checkpoint with the same parameter count. For a base B and derivatives S and M, coefficients s and m yield B + s × (S − B) + m × (M − B). The code verifies both chains of parent digests and visits a tied embedding only once. Mixing checkpoints trained from different initializations is unsupported. Example names below refer to two runs fitted from the public release.

```bash
CUDA_VISIBLE_DEVICES="" python -m climb.blend --base released --name combined --component release-science=0.75 --component release-math=1.0
CUDA_VISIBLE_DEVICES="" python -m climb.verify_blend --online combined
```

The second command reconstructs the changes from the recorded parent checkpoints on CPU, checks exact equality for every saved tensor and compares all logged norms and the cosine with W&B. Its receipt is in `$SI_ROOT/audit/blends`. Score the resulting model with the same `choices`, `math_eval` and `paired text` commands as any trained checkpoint.

The goal is to retain gains on one task when specializing on another. Evaluate the combined model independently and compare it to both of its components. Report the total supervision of both branches. A model that descends from the public release always includes that release's earlier work.

### Longer training and the short optimizer screen

The short screen uses a fresh 125M-position draw with the same phase proportions as B. Keep all inputs fixed across learning rates. The four pairs and selection rule are in [the pilot protocol](PROTOCOL.md).

```bash
python -m climb.mix quota --tokens 125000000
python -m climb.long_mix --check-only quota --tokens 125000000
python -m climb.pretrain --name g01-low-low-73m-125m --tokens 125000000 --recipe quota --group lr125 --micro 16 --dynamic-muon --pack-projections --lr 0.0006 --muon-lr 0.0006 --cooldown .2 --eval-every 250
python -m climb.pretrain --name g02-high-low-73m-125m --tokens 125000000 --recipe quota --group lr125 --micro 16 --dynamic-muon --pack-projections --lr 0.0012 --muon-lr 0.0006 --cooldown .2 --eval-every 250
python -m climb.pretrain --name g03-low-high-73m-125m --tokens 125000000 --recipe quota --group lr125 --micro 16 --dynamic-muon --pack-projections --lr 0.0006 --muon-lr 0.0024 --cooldown .2 --eval-every 250
python -m climb.pretrain --name g04-high-high-73m-125m --tokens 125000000 --recipe quota --group lr125 --micro 16 --dynamic-muon --pack-projections --lr 0.0012 --muon-lr 0.0024 --cooldown .2 --eval-every 250
```

Verify the four training histories and rescore their text blocks to estimate joint effects. The first scoring pass uses the GPU. Later invocations use cached block losses. Append any additional matched 125M runs to the analysis command for ranking. The four factorial effects always come from the original grid.

```bash
ids=(g01-low-low-73m-125m g02-high-low-73m-125m g03-low-high-73m-125m g04-high-high-73m-125m)
CUDA_VISIBLE_DEVICES="" python -m climb.verify --online "${ids[@]}"
python -m climb.rates "${ids[@]}"
```

The additional rate trials keep the same 125M options and change only the name and the two peak rates. The selected pair gets two fresh 500M runs on the original quota stream. Here the five-block run also saves two intermediate states for a gradient diagnostic. Reuse B01 and D01 as controls.

```bash
python -m climb.pretrain --name g08-rates-73m-500m --recipe quota --group lr500 --micro 16 --dynamic-muon --lr 0.0048 --muon-lr 0.0024
python -m climb.pretrain --name g09-routed-73m-500m --recipe quota --group lr500 --micro 16 --dynamic-muon --lr 0.0048 --muon-lr 0.0024 --attn-res-blocks 5 --route-kernel --pack-projections --snapshot-step 820 --snapshot-step 1205
```

After running `climb.verify --online` on the training runs, `climb.verify_eval --online` on their development science scores and `climb.paired text` on each model against B01, run `CUDA_VISIBLE_DEVICES="" python -m climb.confirm_rates`. It checks the shared data, batch, rates and schedule and writes `$SI_ROOT/audit/rate-confirmation.json`. The four models share each bootstrap draw. The contrast includes an implementation change in the five-block model.

For the gradient diagnostic, add `--snapshot-step 750` to G08. We retained an identical copy of the rolling step-750 checkpoint during the original run. It also works at `$SI_ROOT/audit/spike-probe/g08-pre.pt`. The following commands reconstruct the inputs and check the ranks against all six verified training histories. Run the two replays on an idle GPU. The final calls check the label partition, gradient consistency and all reported values against W&B.

```bash
CUDA_VISIBLE_DEVICES="" python -m climb.spikes scan
CUDA_VISIBLE_DEVICES="" python -m climb.spikes compare
python -m climb.gradient g08
python -m climb.gradient g09
CUDA_VISIBLE_DEVICES="" python -m climb.gradient g08 --verify
CUDA_VISIBLE_DEVICES="" python -m climb.gradient g09 --verify
```

Each replay keeps the original document mask and shifts only the loss mask. The two parts use the same denominator as the complete batch. The `remaining_mean_norm` column rescales the remaining gradient by the number of its own labels. Only G09 replays from the weights immediately before each update. All five G08 batches share one frozen state.

The gradient probes write to `g08-gradient-f64` and `g09-gradient-f64`. The CPU code converts blocks of the FP32 gradients to double precision before taking inner products. A first probe using independent FP32 norm and dot reductions over nearly 73 million coordinates violated the projection bound on three batches. We excluded that probe and replayed the same frozen weights. The report accepts only the updated probes. Training and clipping run separately on the GPU.

The longer run uses the separate extended pools. The two percentage tables in [long_mix.py](long_mix.py) allocate exactly 70% and 30% of training positions. This is a new mixture, so the difference from a 500M run will include both more data and changes in the data sources. The script verifies the packed file, scans all benchmark prompts, then independently scans the full math prompts and versions without their first token. Inspect the local summary and the short matches before training. Shared text can occur even after these checks.

```bash
CUDA_VISIBLE_DEVICES="" python -m climb.long_mix --tokens 2500000000
python -m climb.spans --widths 16 32 64 --streams extended-2500000000-1337
```

For additional task comparisons, use `--clean --extra-stream extended-2500000000-1337` on the paired evaluator to exclude the union of exact prompts from A, B, C and the extra stream. For text comparisons use `climb.sensitivity` with `--streams baseline-500000000-1337 quota-500000000-1337 curated-clean-500000000-1337 extended-2500000000-1337`. The full, unfiltered scores remain the primary results.

The same verifier accepts completed supervised and preference runs. Run it on the CPU so it can check data and logged history while another model trains.

```bash
CUDA_VISIBLE_DEVICES="" python -m climb.verify --online a01-science a01-math
```

It reconstructs every minibatch from the pinned pools, plan and seed, verifies unpadded positions, labels, learning rates, checkpoint identity and parameter count, then compares the online per-step history with the local journal. The last few rows can take a minute to become searchable. Science labels count the scored tokens of all continuations. Preference labels count both responses, and assistant-only labels count just the completion. Those denominators have different meanings.

### Optional attention replay

The original three pretraining runs use FlexAttention. An optional replay uses [PyTorch variable-length attention](https://docs.pytorch.org/docs/2.14/nn.attention.varlen.html) with a separate segment per document fragment. The [FlashAttention window](https://github.com/Dao-AILab/flash-attention#how-to-use-flashattention) includes both endpoints. For a causal window of 1,024 tokens, use 1,023 positions on the left and zero on the right. RoPE positions still follow the original 2,048-token rows. The final token of a document attends to the same document.

```bash
python -m pytest -q tests/test_varlen.py
python -m climb.bench --source snapshot-a01-si1-73m-500m-3500 --name bench16flash --micro 16 --dynamic-muon --varlen 80 --measure 24
```

The argument rounds the number of segments up to the next multiple to stabilize compiled tensor shapes. Trailing empty segments add no training targets. The tests cover document boundaries, repeated EOS tokens, padding, the local window edge and BF16 forward and backward agreement with dense masked attention. Use CUDA for the numerical checks. The replay loads an existing checkpoint and saves only its own timing and loss journal.

For the 125M version of the curated mix, build its parent and apply the same document replacement rule used for C. The original FineMath document is at a different offset in this stream. Its replacement must come from outside that specific parent. Verify using the pinned screen digests.

```bash
python -m climb.mix curated --tokens 125000000
python -m climb.clean_c --tokens 125000000
python -m climb.long_mix --check-only curated-clean --tokens 125000000
python -m climb.reproduce --screen
```

Use only the corrected `curated-clean` file for training. The 125M versions of B and C use fresh two-phase packings, with their own phase transition at 87.5M.

### Additional grade-school word problems

For an optional, separately tracked supervised pool, run `python -m climb.orca --fetch` and rerun `python -m climb.check_math` after preparing the data guards and proxy above. This uses [Microsoft's Orca-Math release](https://huggingface.co/datasets/microsoft/orca-math-word-problems-200k/tree/29255d1770cc4eac66e5e7fa378cba542c026350), described in the [Orca-Math paper](https://arxiv.org/abs/2402.14830). The file is pinned by revision and SHA-256. The pool name is `orca`.

The public answers are free-form. Require one positive integer in an explicit conclusion, agreement with the right side of the last equation and at least one calculation that the simple two-operand checker accepts. Reject detected contradictions and common ambiguous formats. Exclude original GSM8K and OpenMath prompt variants by number-normalized question shape and scan for protected anchors. The filter retained 3,941 of 200,035 rows on the pinned data. The model that wrote the answer also wrote the equation, so these checks do not give independent evidence that the answer is right. Keep the pool optional and test it against an unchanged control.

For repeated science fits, optionally run `CUDA_VISIBLE_DEVICES="" python -m climb.cache_science` once. Its default source order is `arc_easy,arc_challenge,sciq,obqa,qasc`. The preparation step compares every saved question, answer option, label and sequence length with the original. The cache key changes with the data, order, protected text, tokenizer and preparation code. Fitting loads it if present and verifies its content hash. The end-of-run verifier independently tokenizes the original sources again.

### Memory use and optional retention during fitting

Variable-length batches can fragment the default CUDA allocator on a 24 GiB card, including cases where the peak live tensors fit comfortably. We used `PYTORCH_ALLOC_CONF=expandable_segments:True` on WSL for the math fits after step 21 of the first fit. On this build it let us keep the original 12,288 padded-position cap. For pretraining use the original static shapes.

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True python -m climb.fit --source released --name r02-science --method science --lr 0.00002 --pools arc_easy,arc_challenge,sciq,obqa,qasc --retain-kl 2
```

The optional weight multiplies the average forward KL divergence between the fixed parent and the learner on positions from the pinned B training stream. Replay samples are a deterministic function of the seed and update number. Packed attention is masked at EOS and EOS inputs cannot supply a target. Each update uses 2,048 extra input positions per model and scores 256 distributions. The optimizer sees both gradients before clipping. The task label counter and task input rate exclude replay. W&B records separate replay counts and losses. The finished checkpoint only contains the learner.

### Checking downstream scores

```bash
CUDA_VISIBLE_DEVICES="" python -m climb.verify_eval --online released-dev released-math-dev released-math-proxy
```

The verifier checks the model, dataset and local metric receipts. It recomputes choices from option scores and lengths, reparses the saved math completions against the local references, checks item ordering, and compares the W&B summary with the local journal. It writes hashes and counts in `$SI_ROOT/audit/evaluations`. It does not generate new answers. Omit `--online` to check local files only.

### Testing shorter solutions

```bash
CUDA_VISIBLE_DEVICES="" python -m climb.diagnose released a01-math
CUDA_VISIBLE_DEVICES="" python -m climb.equations
CUDA_VISIBLE_DEVICES="" python -m climb.check_math
```

The diagnostic reads only development outputs. It reports how often any eight consecutive words, numbers, math commands or punctuation marks repeat at least four times. It also checks a subset of simple arithmetic statements. An answer can be correct even when a step looks inconsistent. These flags have no effect on test scores.

The optional pool `equations` is a paired replacement for `gsm`. It has exactly the same 6,961 prompts in the same order, down to the chat effort setting. Use it *in place of* `gsm` for the solution-length comparison. Check every annotated calculation with exact rational arithmetic and require the last result to equal the reference answer. If any check fails or the new solution would be longer, retain the original. This shortened 6,453 responses and reduced the assistant label count from 794,805 to 419,336. The two corpora share all questions. Adding the record counts would double-count them. Changing sequence length also changes batching and the number of updates at fixed epochs.

### Timing a larger microbatch on a new architecture

Use a saved pretraining checkpoint at step 250, followed by at least 34 full training updates. To preserve that step directly in a new run, pass `--snapshot-step 250` to pretraining. A hard link to the completed file before the next atomic save serves the same purpose.

```bash
python -m climb.bench --name bench-d01-m8 --source snapshot-d01-attnres-73m-500m-0250 --micro 8 --dynamic-muon --warmup 4 --measure 30
CUDA_VISIBLE_DEVICES="" python -m climb.compare_replay d01-attnres-73m-500m bench-d01-m8
```

The comparison checks checkpoint, original run, data hashes and both token cursors before reporting throughput. It compares steps 255–284 in the original journal with the corresponding 30 replay updates. The replay uses a private copy of the weights and optimizer. A speed ratio compares everything that changed between those two configurations. Check the optimizer and attention flags as well as the batch size. Memory peaks cover the whole process up to the end of the interval, including warmup.

### Recording model selection

Before opening the test results, assign roles separately for multiple-choice and math evaluation. The following preview exercises the tool without scoring the test questions or writing a selection.

```bash
CUDA_VISIBLE_DEVICES="" python -m climb.selection preview \
  --choices reference=released --choices pilot=a01-science \
  --math reference=released --math pilot=a01-math
```

For the actual selection, replace `preview` with `freeze` and provide the chosen entries. Use repeated `--choices role=name` and `--math role=name` arguments. A model can fill more than one role. The receipt includes the full ancestry of the selected checkpoints, all blend coefficients, evaluator file hashes, dataset hashes and decoding settings. The default path is `$SI_ROOT/audit/selection.json`. Record its SHA-256 externally before generating any test answers. The command refuses to replace a prior selection or to start one after a test run is logged in the experiment root.

After running the listed evaluations with `--suite test` and verifying them with `climb.verify_eval --online`, run `CUDA_VISIBLE_DEVICES="" python -m climb.selection check`. Compare the digest it prints with the original receipt digest. This checks the local record of the runs. It cannot establish anything about independent benchmarks or the training history of an external release.

The headline comparison uses the same three roles on both suites. Set `reference=released`, `scratch` to the chosen combined scratch checkpoint and `derivative` to the chosen combined release-derived checkpoint. Add the separate controls and specialists as other roles. Compute four-domain text measurements with `climb.paired text` for every included checkpoint. After the full test selection check, run `CUDA_VISIBLE_DEVICES="" python -m climb.scoreboard` and regenerate the offline report.

The scoreboard reads only verified saved predictions. It compares each model to the same public reference, reports 95% intervals for all differences and adds 98.75% intervals for the four primary differences. The main science average uses raw ARC-Easy, character-normalized ARC-Challenge and raw SciQ. Transfer checks display normalized HellaSwag and raw PIQA and WinoGrande. The detailed paired evaluator also keeps both normalizations where available.

Model cost counts a common ancestor once. Local active seconds cover the training updates that led to the selected weights. Validation, checkpoints, external pretraining and discarded pilots are separate. Additional input and label totals include the fitted model's training stages after pretraining. Replay and policy generation have separate columns. Earlier post-training on the published model is outside those local counts.

### Probing the architecture

After training a routing or bigram variant, use the following commands. The intervention runs on the isolated trained network and saves measurements separately. It has no effect on the saved weights.

```bash
python -m climb.intervene d01-attnres-73m-500m
python -m climb.intervene --by-exposure e01-bigram-73m-500m
```

The routing probe computes per-layer means on eight training windows. It measures held-out loss with those fixed means and with uniform weights. The bigram probe measures the change after disabling the new input projection. The per-domain and paired results are in the respective `-pathways/complete.json` files. The protocol describes what these checks can establish.

### Experimental residual reduction

An optional benchmark uses a Triton implementation of the residual attention computation and its backward pass. It operates on 512-dimensional activations with two through six sources. The singleton case, evaluation and inference retain the upstream implementation. Its wrapper keeps the original parameters, names and state dictionary. The first 500M attention-residual comparison uses the regular upstream routing code throughout.

```bash
CUDA_VISIBLE_DEVICES="" TRITON_INTERPRET=1 python -m pytest -q tests/test_route_kernel.py
python -m pytest -q -s tests/test_route_kernel.py
python -m climb.bench --source snapshot-d01-attnres-73m-500m-0250 --name bench-d01-route --micro 8 --dynamic-muon --route-kernel
```

Use the CUDA tests for BF16. The full-precision interpreter checks the formula, including all input gradients. CUDA tests also compare the low-precision contractions and compiled execution. Use the same 30 timed updates from `bench-d01-m8` as the speed reference for this kernel. Keep the batch, optimizer path and device fixed between the two replays.

### Exposure to adjacent pairs

The offline count reads the exact B and E input file and preserves 2,048-token context boundaries. It uses a dense uint32 count array of roughly 4 GiB plus temporary storage. Run it on the CPU, then compare per-position losses after the `climb.sensitivity` runs have populated their caches.

```bash
CUDA_VISIBLE_DEVICES="" python -m climb.pair_usage
CUDA_VISIBLE_DEVICES="" python -m climb.pair_usage --compare b01-token-73m-500m e01-bigram-73m-500m
```

See `$SI_ROOT/audit/pair_usage` for distinct input counts, per-table traffic, development sample sizes and paired changes. All allocated embedding rows count toward the model budget. A position uses one row in each of the two tables.

### Comparing two speed runs

```bash
CUDA_VISIBLE_DEVICES="" python -m climb.paired_replays bench16dynamic bench16flash --online
CUDA_VISIBLE_DEVICES="" python -m climb.paired_replays bench-d01-m8 bench-d01-route --online
```

This compares two independent replays, while `climb.compare_replay` compares an original training journal with a replay. The two replays must start from the same checkpoint, corpus, step and position. They must also agree on device model, tokens per update, number of warmup steps and number of measured steps. The report lists the settings that changed. Check the commit of each run for other differences. The online option checks each W&B row for the step, positions, warmup indicator, loss, gradient norm, elapsed time, and peak allocated and reserved memory.

Timing excludes warmup. Loss and pre-clipping gradient norm checks include warmup. Only the first update has exactly the same starting weights on each path. Later differences can accumulate as the optimizers follow slightly different trajectories. The largest relative norm change divides the absolute gap by the norm in the reference run. Norm agreement alone cannot establish that the gradient vectors agree.

### Grouping projection matrices

```bash
python -m climb.bench --source snapshot-a01-3500 --name bench16pack --micro 16 --dynamic-muon --pack-projections --warmup 4 --measure 24
CUDA_VISIBLE_DEVICES="" python -m climb.paired_replays bench16dynamic bench16pack --online
```

The experimental flag groups Q, K and V into one input projection in each attention layer. It also groups the two input projections in each feed-forward layer. We concatenate the weights for the matrix multiply and split its output, leaving the underlying parameters and their optimizer states separate. The change affects training only. The reference run uses the same 24 cooldown updates, the same starting weights and the same optimizer. The matching dashboard shows profile comparisons once both W&B histories have been verified.

### Checking the frozen diagnostic runs

```bash
CUDA_VISIBLE_DEVICES="" python -m climb.verify_probes --online d01-attnres-73m-500m-pathways
CUDA_VISIBLE_DEVICES="" python -m climb.verify_probes --online --paired snapshot-b01-token-73m-500m-2500-shift snapshot-d01-attnres-73m-500m-2500-shift
```

To reproduce the second line, keep a snapshot at step 2,500 for each run, then use `climb.shift` on each snapshot. The checker regenerates the sampling offsets, checks the data and checkpoint hashes, counts eligible labels in each block and recomputes the unpaired change of mixture at fixed weights. For models with the same stream, position and sample, the optional paired comparison resamples 16,384-position blocks within each phase. It reports the difference between the models on the old mix and on the new mix, and the change in their gap. The two phases contain different windows and have independent bootstrap draws.

For an intervention, the checker validates the original loss, holdouts, calibration positions if applicable, branch summaries and loss arithmetic. These are consistency checks on saved results. They do not rerun the model. The online option checks all scalar results against the W&B summary. See `$SI_ROOT/audit/probes` for the receipts.

### Applying the replay results

```bash
python -m climb.bench --source snapshot-d01-attnres-73m-500m-0250 --name bench-d01-route16 --micro 16 --dynamic-muon --route-kernel
CUDA_VISIBLE_DEVICES="" python -m climb.paired_replays bench-d01-route bench-d01-route16 --online
```

Both `climb.pretrain` and `climb.bench` accept `--pack-projections` and `--route-kernel`. The latter requires a 512-wide model with positive `--attn-res-blocks` of at most five. Enable them explicitly when starting a fresh run. They are off by default. Both changes affect training only and keep the same parameter objects. The optimizer still updates each projection separately. The pretraining logger records the flags when enabled and checks them on resume. The normal inference implementation loads the weights without either flag.

On this GPU, the eight-sequence D replay using the fused residual reduction processed 124,749 positions/s versus 93,773 for the upstream version. Both used four warmups and the same 30 timed updates. Peak live memory fell from 18.83 to 10.07 GiB. Grouped projections on an ordinary-residual A checkpoint increased the rate from 148,031 to 156,351 positions/s in a separate 24-update cooldown comparison. Device, initial compile cost, tensor shapes and GPU load can affect the result. The benchmarks alone cannot certify long-run training quality.

### Magnitude of the learned pair contribution

For E, keep checkpoints with `--snapshot-step 500 --snapshot-step 1000 --snapshot-step 2500`. These positions all fall before the late mixture switch. The original step 500 and 1,000 snapshots used hard links to the periodic saves. With the exposure groups from `climb.pair_usage` on disk, run

```bash
CUDA_VISIBLE_DEVICES="" python -m climb.pair_signal snapshot-e01-bigram-73m-500m-0500 snapshot-e01-bigram-73m-500m-1000 snapshot-e01-bigram-73m-500m-2500 e01-bigram-73m-500m
```

This measures the FP32 norm of the projected pair vector divided by the norm of the token embedding at each eligible development position. It reads the same input sequences at every checkpoint and uses no future labels. The exposure bins remain fixed by the full 500M input file. At intermediate checkpoints those are eventual counts in the file, so they include positions still to come. A large norm does not tell us whether the feature helps prediction. The with-and-without inference check measures reliance on the feature. The comparison with B measures the net effect of the parameter trade.

After the 131.072M evaluation, the early gap between E and B had closed. We added a retrospective check on how the pair feature was used at each stage of learning. Unlike the final training comparison, these checkpoints were chosen in response to the initial results. Use the saved snapshots only. The intervention first recomputes ordinary development loss on the snapshot, then scores the same labels with the projection set to zero on an in-memory copy.

```bash
python -m climb.intervene --by-exposure --snapshot snapshot-e01-bigram-73m-500m-0500
python -m climb.intervene --by-exposure --snapshot snapshot-e01-bigram-73m-500m-1000
python -m climb.intervene --by-exposure --snapshot snapshot-e01-bigram-73m-500m-2500
CUDA_VISIBLE_DEVICES='' python -m climb.verify_probes --online snapshot-e01-bigram-73m-500m-0500-pathways snapshot-e01-bigram-73m-500m-1000-pathways snapshot-e01-bigram-73m-500m-2500-pathways
```

With `--by-exposure`, set up the development groups through `python -m climb.pair_usage` before scoring. Each within-domain interval uses the same 8,192-token block size as the trained-model contrast. Disabling the feature affects the whole context. A change on an unseen adjacent pair can reflect features on preceding tokens and row sharing. The optional group estimates cannot attribute the loss change to an isolated token. Every group is defined by its count in the completed pretraining file, even on early checkpoints. The verifier rechecks the number of examples in each bucket and recovers the overall domain loss and difference by weighting the buckets.

The local report exports `data/pair_norms.csv` and `data/pair_exposure.csv`. In the former, `median` is the per-position norm ratio. In the latter, `reference` and `candidate` are losses and `reference_model` and `model` identify the weights. Use the `contrast` column to separate changes between trained models from the loss of an existing feature at inference.

### Timing the vocabulary loss

The optional Triton kernel reads each row of the output projection, applies the logit softcap and reduces the row to a loss. It saves the raw projection, labels and two FP32 scalars per row. Backward recomputes the softcap. In eager math supervision it rounds the capped scores and their gradients to BF16. The experimental pretraining replay keeps these intermediate quantities in FP32, following the fused Inductor graph we observed locally. Check numerical differences on the target GPU.

```bash
TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES="" python -m pytest -q -s tests/test_capped_loss.py
python -m pytest -q -s tests/test_capped_loss.py
python -m climb.bench --source snapshot-a01-3500 --name bench16ce --micro 16 --dynamic-muon --pack-projections --warmup 4 --measure 24 --loss-kernel
CUDA_VISIBLE_DEVICES="" python -m climb.paired_replays bench16pack bench16ce --online
```

For training with supervision, use a discarded prefix to compare the two paths. The profile keeps the original learning-rate schedule and minibatch order. It deliberately writes no checkpoint. There is a separate `--route-kernel` flag for the residual attention model. The standard science objective, model export and all inference and benchmark scoring paths keep their original loss calculation.

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True python -m climb.fit --name profile-b01-standard --method math --source b01-token-73m-500m --lr 0.0002 --pools 'gsm*2,gsm_aug,math_aug' --profile-steps 56
PYTORCH_ALLOC_CONF=expandable_segments:True python -m climb.fit --name profile-b01-ce --method math --source b01-token-73m-500m --lr 0.0002 --pools 'gsm*2,gsm_aug,math_aug' --profile-steps 56 --loss-kernel
CUDA_VISIBLE_DEVICES="" python -m climb.fit_profile profile-b01-standard profile-b01-ce
CUDA_VISIBLE_DEVICES="" python -m climb.fit_profile profile-b01-standard profile-b01-ce --online
```

The paired prefix check uses the first six updates for warmup and the remaining 50 for elapsed time. It replays the full batch plan on the CPU to verify token and label counts. The online option checks every timing and training metric used for the comparison. Prefix runs have their own W&B group and cannot be resumed as training runs. Use `data/fit_profiles.csv` in the generated dashboard directory for the measurements.

### Checking the document-order comparison

```bash
CUDA_VISIBLE_DEVICES="" python -m climb.order_audit
```

This recovers the document sampler’s source draws, checks per-phase document and token totals, then hashes the original fragments in the permuted order to recover the second training stream exactly. It counts the tokens each prediction can attend to directly, including the current input. The first input in a document or 2,048-token row can see only itself. The last word still predicts EOS. An input of EOS has no loss. Other layers can carry information farther than a single local attention window.

See `data/visibility.csv` for the same prediction in each file, aggregated by source and attention window. The file `data/order_sources.csv` records source positions over each interval between validation points and at the 350M mixture boundary. These two files use different units. The first counts supervised labels. The second counts all positions including EOS.

### Does the supporting passage matter?

These are development diagnostics. Each source needs a completed science validation run. The first command reuses its saved option scores. The second uses the GPU to remove and permute passages on the same 1,000 SciQ validation questions. The two verification commands recompute choices and paired changes, checking W&B summaries.

```bash
CUDA_VISIBLE_DEVICES='' python -m climb.evidence literal a01-si1-73m-500m a01-science
python -m climb.evidence score a01-si1-73m-500m a01-science released r01-science
CUDA_VISIBLE_DEVICES='' python -m climb.evidence verify --online a01-si1-73m-500m a01-science
CUDA_VISIBLE_DEVICES='' python -m climb.evidence verify --online released r01-science
```

An option matches when its normalized words occur contiguously in the passage. The simple rule assigns equal probability to every match, or one quarter to each option if nothing matches. Its score is an expectation. Replacement preserves the multiset of nonempty passages. Original blank passages remain blank. The paired difference in gains is the gain from supervision with the original support minus that gain under the modified prompt. Confidence intervals resample questions while keeping all four decisions for each question together. A single permutation cannot describe variability over replacement passages.

### Rollout decoding speed

See the [BF16 and FP8 KV cache experiment](CACHE.md) for matched decode measurements on the 73M release, input and storage checks, and online verification commands. This optional experiment is separate from the training and task-evaluation commands.

### How much do the hosted stories buy?

For this comparison prepare `stories`, `equations`, `rephrased` and `agreed` first. The commands below follow the [equal-budget comparison](DOWNSTREAM.md#matching-the-cost-of-the-extra-stories). The public comparison chooses whole training records without modifying tokens or assistant masks. It fails if the exact total number of labels cannot be matched. New wording from another teacher run can change the lengths.

```bash
CUDA_VISIBLE_DEVICES="" python -m climb.match_stories
CUDA_VISIBLE_DEVICES="" python -m climb.check_math
export PYTORCH_ALLOC_CONF=expandable_segments:True
for extra in stories matched
do
    name="b01-math-$extra"
    if [ "$extra" = matched ]; then name=b01-math-public; fi
    python -m climb.fit --name "$name" --method math --source b01-token-73m-500m \
        --lr 0.0002 --pools "gsm*2,gsm_aug,math_aug,$extra"
    python -m climb.math_eval --source "$name" --suite dev
    python -m climb.math_eval --source "$name" --suite proxy
done
python -m climb.paired mathdev b01-math-stories-math-dev b01-math-public-math-dev --clean
python -m climb.paired mathproxy b01-math-stories-math-proxy b01-math-public-math-proxy
```

The receipt at `$SI_ROOT/audit/matched.json` reports source counts, the number of distinct public records and the largest per-step difference in supervised labels. The public control includes some questions already used in the common portion of supervised training. The synthetic arm uses multiple sets of numbers for each accepted template.

### Counting repeated passages in a training file

Run `CUDA_VISIBLE_DEVICES="" python -m climb.repetition` after preparing the baseline, quota, cleaned curated and extended streams. With less data, use `--streams baseline-500000000-1337` or a list of prepared stream names. A C++17 compiler is required. The scan writes aggregate counts and fingerprints in `$SI_ROOT/audit/repetition`. Temporary sampled text stays local and is deleted on exit.

For each width the audit draws 131,072 distinct starting positions uniformly from all valid spans that fit inside one document. It checks whether an earlier document contains the same sequence of token IDs. The scanner compares bytes before accepting a match and the Python caller checks all nontrivial matches again. Replaying the original source choices and checking their document and token totals identifies the sources of both copies. If the first identical copy was in the same document, only the separate within-document count increases. No test data are used.

These statistics describe repeated windows. They cannot be interpreted as the share of redundant training tokens or the number of duplicate documents. See [the sampling plan](PROTOCOL.md#repeated-passages-within-one-training-stream).

See the [10B curation plan](SCALING.md) for a prospective larger mixture and the difference between its source targets and the 2.5B input file. Choose **Proposal** in the dashboard's data table to inspect the targets and the minimum additional supply needed from each dataset.

### Comparing two initializations on the same development items

After the individual runs pass `climb.verify --online`, their science results pass `climb.verify_eval --online` and their text blocks have been saved by the pairwise comparisons, use the command below.

```bash
CUDA_VISIBLE_DEVICES="" python -m climb.seed_pairs
```

Use `--arms a b` for an early comparison with just two completed recipes. The command resamples items within domains, keeping all four predictions on each item together. The intervals describe the fixed trained copies. The report exports the combined comparisons and gains and losses per question group to `data/seed_pairs.csv`. For separate results per model seed use `data/effects.csv`.

For decoding experiments see `data/decode.csv` for verified individual runs and `data/pooled_decode.csv` for throughputs pooled by total time with the same model, hardware and block settings. If a configuration has multiple trials on the same seed, the report keeps the individual rows and omits a pooled estimate for that configuration.

### Following development accuracy over a longer run

When starting the 2.5B run with validation every 1,000 updates, add `--snapshot-step 4000 --snapshot-step 8000 --snapshot-step 13000 --snapshot-step 17000`. The snapshots retain optimizer state for these four steps, requiring about 2.43 GiB of extra disk space. The example below takes the original training name in `RUN`.

```bash
for step in 4000 8000 13000 17000
do
    python -m climb.choices --suite dev --source "snapshot-${RUN}-${step}" --snapshot
done
python -m climb.choices --suite dev --source "$RUN"
python -m climb.paired dev "snapshot-${RUN}-4000-dev" "${RUN}-dev"
CUDA_VISIBLE_DEVICES="" python -m climb.verify_eval --online "snapshot-${RUN}-4000-dev" "${RUN}-dev"
```

The snapshot loader checks the requested step, training receipt, dataset hash, processed positions and recorded validation metrics against the training journal. It only accepts development evaluation. A test run requires a completed checkpoint. Wait for W&B to index the full histories before the online check.

### Checking the last operation

After verifying the normal math development runs, use the [development-only diagnostic](DOWNSTREAM.md#supplying-the-last-operation-on-development-questions) to measure how often the model can finish a supplied equation. The code fixes the GSM8K training holdout and has no option for test data.

```bash
python -m climb.last_equation released a01-math
CUDA_VISIBLE_DEVICES="" python -m climb.last_equation released a01-math --verify
```

The first command stores only the generated suffixes and aggregate results locally. W&B receives the counts. The second command reconstructs the examples, checks the original evaluation digest, rescores the generated token IDs and matches the W&B summary. Run the check after indexing. For offline measurement use `--offline` on both commands after the corresponding offline evaluation checks.

### Verifying the extended training stream

After preparing the larger pools and packing the long run, execute `CUDA_VISIBLE_DEVICES="" python -m climb.reproduce --screen --extended`. This includes the proxy selection, all 19 source token files, the packed 2.5B positions with their lookahead, the realized shares and the prompt audits. To build independent copies from the pinned raw data in a fresh local temporary directory, add `--rebuild --workers 4`. Reserve about 24 GiB for this full rebuild, in addition to the original files. This check uses the CPU and can take more than an hour.

### Short solutions for rephrased questions

For a paired comparison on the MetaMathQA questions from the earlier optional data preparation, run the following.

```bash
CUDA_VISIBLE_DEVICES="" python -m climb.rewrite_traces
CUDA_VISIBLE_DEVICES="" python -m climb.check_math
```

To test the change during supervised math fitting, replace `rephrased` with `rephrased_equations` in the pool list. This reuses the original questions, prompting effort and target final answers. It shortens the explanation when the source GSM8K training record has exactly verifiable calculator annotations and the rewrite preserves the numeric mentions. The program reconstructs each input record against the raw files, then checks prompt-token identity and label agreement. Rephrasing can still alter the meaning of a problem. The variant changes the number of answer labels and the batch plan.

### One checkpoint for science and math

Follow the [development rule](DOWNSTREAM.md#selecting-one-combined-checkpoint-per-family) separately for each family. With the same parent, make three blends using 0.25, 0.5 and 0.75 of the science change and the full math change. For each, run `climb.choices --suite dev`, both `climb.math_eval --suite dev` and `climb.math_eval --suite proxy`, and `climb.paired text PARENT BLEND`. Verify the three evaluation journals, each component run and the blend against W&B. Keep the standard run names for the evaluation scripts.

```bash
CUDA_VISIBLE_DEVICES="" python -m climb.verify_blend --online joint25 joint50 joint75
CUDA_VISIBLE_DEVICES="" python -m climb.joint joint25 joint50 joint75
```

The selection script checks parent identities, parameter counts, the three coefficients and the two independent training receipts. Its scores come from the verified development journals. It saves `$SI_ROOT/audit/joint/PARENT.json`. Regenerating the report adds a comparison table and `data/joint.csv`. The selection receipt for the full set of tests is a separate step.

### Checking for similar math questions

This separate overlap analysis uses all eleven prepared supervision pools. The [criteria](DOWNSTREAM.md#near-matches-in-math-prompts) were fixed in `9d542bb`. The first command makes a local list of excluded question IDs. Running it again checks that the exclusions have stayed fixed. The other two commands read existing development evaluations with online receipts and remove those IDs from both sides of the comparisons.

```bash
CUDA_VISIBLE_DEVICES="" python -m climb.near_math
CUDA_VISIBLE_DEVICES="" python -m climb.near_math --compare released r01-math --suite dev
CUDA_VISIBLE_DEVICES="" python -m climb.near_math --compare released r01-math --suite proxy
```

We obtained SHA-256 `5696ebc5e8481ee15fa806671092f9ea572f59484e88288d4b5160665db1393d` for `$SI_ROOT/audit/near-math.json` with the hosted and length-matched pools included. The dashboard exports counts to `data/near_questions.csv` and includes the paired comparisons under the filter “exclude similar math prompts”. Use `--suite test` only for existing verified final evaluations. Primary scores retain all prompts.

### Additional practice with paired arithmetic traces

Run these after the original supervision and holdouts are ready. They keep their own data directory at `$SI_ROOT/practice`. The four [TinyGSM](https://huggingface.co/datasets/TinyGSM/TinyGSM) shards and expected file hashes are in [tinygsm.json](tinygsm.json). [arithmetic_data.py](arithmetic_data.py) parses the records as data and follows a small set of allowed arithmetic operations. No input program is run.

```bash
export CUDA_VISIBLE_DEVICES=""
python -m climb.practice scan --fetch --workers 2
python -m climb.practice select
python -m climb.practice_build
python -m climb.practice_build --verify
```

The sampler orders normalized templates by seeded hash within each difficulty group. It keeps the first eligible occurrence of a template. It assigns 49,152 problems with one calculation, 98,304 with two and 114,688 with three through seven. Each problem is encoded twice with the same medium-effort prompt. One response contains just the intermediate calculations and final answer, the other includes short labels from variable names where possible. Both use the standard chat template.

The verification pass recreates each example from its source row. It checks every expression with separate rational arithmetic, checks both sets of input and target tokens and verifies that the two versions share the identical prompt. It also compares the decoded prompts to protected questions and repeats the full-question token scan. The local receipt is `$SI_ROOT/audit/practice.json`. Use `tiny_plain` and `tiny_named` separately in a math fit. Adding the two pool sizes as distinct examples would double count all of the questions. A verified numerical expression can still be the wrong operation for a particular story.

### Training on fresh samples

The [online comparison](DOWNSTREAM.md#does-a-faster-cache-help-when-we-train-on-sampled-answers) uses the local instruction overlap audit, the released checkpoint and the same 8,192 training prompts. Each step samples 512 new completions. Cache precision is a generation setting. Evaluate the final checkpoints with the usual BF16 greedy math harness.

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True
python -m climb.policy --name r-online-bf16 --source released --cache bf16
python -m climb.policy --name r-online-fp8 --source released --cache fp8
CUDA_VISIBLE_DEVICES="" python -m climb.verify --online r-online-bf16
CUDA_VISIBLE_DEVICES="" python -m climb.verify --online r-online-fp8
```

Each update logs generation and learning time, cumulative tokens, number of groups with unequal rewards, exact numbers of stopped and valid completions, gradient norms and the loss. Positions and labels count the sequences with nonzero policy advantage. The generation count includes every draw, including zero-advantage groups and the sampled stop when present. The verifier regrades the archived actions, reconstructs the optimizer cursor, checks the state and matches every numeric journal entry against W&B. The local archive uses 65535 as out-of-vocabulary padding. No prompt or answer is sent to the tracker.

After both W&B checks pass, run `CUDA_VISIBLE_DEVICES="" python -m climb.policy_stats r-online-bf16 r-online-fp8` to compare the measured times. The comparison requires the same initial weights, code revision, prompt fingerprint, training settings and hardware model. It reports the whole loop and a second comparison that skips the first four batches. The latter still counts the time between updates. Use the generated `data/policies.csv` to inspect each measurement.

### Timing fixed shapes for math training

The optional `--flat-fit` path keeps the original ordered batches, prompt lengths and causal labels. It combines projections, resets positions at every example, isolates each one with variable-length attention and pads the unused end of the batch in separate segments with no loss. It compiles the model and the row-wise loss on one shape. This changes the kernels, their rounding and the amount of padding that reaches the output projection. The first update also includes compilation time.

Use the same Git revision and GPU for both halves of this timing check. These commands discard all trained weights. The final comparison omits six warmup steps and checks all 56 steps against the batch plan. Allow time for W&B indexing before the online check.

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True python -m climb.fit --name profile-b01-flat-ref --method math --source b01-token-73m-500m --lr 0.0002 --pools 'gsm*2,gsm_aug,math_aug' --profile-steps 56 --batch-tokens 12288 --loss-kernel
PYTORCH_ALLOC_CONF=expandable_segments:True python -m climb.fit --name profile-b01-flat-var --method math --source b01-token-73m-500m --lr 0.0002 --pools 'gsm*2,gsm_aug,math_aug' --profile-steps 56 --batch-tokens 12288 --loss-kernel --flat-fit
CUDA_VISIBLE_DEVICES='' python -m climb.fit_profile profile-b01-flat-ref profile-b01-flat-var
CUDA_VISIBLE_DEVICES='' python -m climb.fit_profile profile-b01-flat-ref profile-b01-flat-var --online
```

This setting applies only to math supervision with `--loss-kernel`. Use the original execution path for the initial matched comparison of the document and token recipes and the two ways of extending the training data.

### Larger set of distinct arithmetic prompts

With the verified first pair in place, run the following three commands. Each command uses only the CPU. The additional 13 files are pinned in [tinygsm_extra.json](tinygsm_extra.json).

```bash
CUDA_VISIBLE_DEVICES='' python -m climb.practice scan --extra --fetch --workers 2
CUDA_VISIBLE_DEVICES='' python -m climb.practice_build --extra
CUDA_VISIBLE_DEVICES='' python -m climb.practice_build --extra --verify
```

Each new pool contains only the additional 786,432 prompts. Use `tiny_plain,tiny_more_plain` or `tiny_named,tiny_more_named` to include the initial 262,144 as well. For four exposures to each of the original prompts, use `tiny_plain*4` or `tiny_named*4`. The check in `$SI_ROOT/audit/practice-extra.json` requires a million distinct templates across the two sets and rechecks the first receipt.

### Checking all saved training runs

For each completed pretraining, supervised, preference or online policy run, run `python -m climb.verify --online NAME` after the final W&B history has appeared. This checks the checkpoint and data, compares the configuration and reads back every numeric field, including sparse validation, timing and checkpoint events. The service can omit empty nested dictionaries. The verifier records these omissions separately and requires every nonempty value. W&B receives training measurements and configuration. No checkpoint upload is required.

```bash
CUDA_VISIBLE_DEVICES='' python -m climb.ledger --strict --weights
python -m climb.report --out ../Climb-Notes
```

The ledger relates run IDs, model parents, digests and the row counts observed in W&B. It rejects a changed local training journal or a missing verification. The optional weights check recalculates every final checkpoint digest. The report exports `data/ledger.csv`. Each row represents a completed training run that saved its model, including experiments that lost. It excludes discarded timing profiles, non-training jobs and the explicitly marked local interruption test. Scores, timing profiles and model combinations have their own verification commands.

For the additional timing pair, use the same Git commit and hardware and reverse the execution order. Score each model on the same two development splits as before. The comparison command below requires completed online verification.

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True python -m climb.policy --name r-online-fp8-7331 --source released --cache fp8 --seed 7331
PYTORCH_ALLOC_CONF=expandable_segments:True python -m climb.policy --name r-online-bf16-7331 --source released --cache bf16 --seed 7331
CUDA_VISIBLE_DEVICES='' python -m climb.verify --online r-online-fp8-7331 r-online-bf16-7331
CUDA_VISIBLE_DEVICES='' python -m climb.policy_stats r-online-bf16 r-online-fp8 --repeat r-online-bf16-7331 r-online-fp8-7331
```

### Replay the same generation workload at four settings

After verifying the original BF16 online policy run, use its saved actions in a controlled experiment on both cache formats. The replay computes fresh logits and samples, then replaces the next input with the archived action. The smaller batches use separate, preallocated caches for each width. This exchanges additional GPU memory for fewer unnecessary decode steps. The four cases share one process, so the process peak also includes buffers for the other cases.

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True python -m climb.compact_bench replay-actions
CUDA_VISIBLE_DEVICES='' python -m climb.compact_bench replay-actions --verify --online
```

The raw local journal is under `$SI_ROOT/runs/replay-actions`. The verified timings are under `$SI_ROOT/audit/compact`. The verification checks the archived action digest, prompt order, stopping times, measurements and online history.

For fresh training samples the policy command accepts `--minimum 32`. The initial batch and this limit must be powers of two, and the generation limit must be a multiple of 16. This path uses ordinary random draws from the live sampler. Moving requests can change their subsequent random numbers. Only the forced replay guarantees identical token histories. After training, the standard policy verifier reconstructs the number of slots used in each batch from the stopping positions. Leaving out the option keeps the original fixed batch size.

### Extra arithmetic with decimals and an integer control

Prepare and verify both earlier TinyGSM collections first. The [comparison plan](DOWNSTREAM.md#a-gap-in-the-arithmetic-data) calls for more examples containing fractional quantities but still with positive integer final answers. Use the already pinned 17 input files. The grammar excludes calls, loops, and all reassignments. The additional parser reads numeric literals as exact fractions, limits intermediate results to four digits after the decimal point and requires exact floor division. Neither preparation command executes the example programs.

```bash
export CUDA_VISIBLE_DEVICES=""
python -m climb.decimal_practice scan --workers 2
python -m climb.decimal_pairs
python -m climb.decimal_pairs --verify
```

The scan produces row IDs and template hashes in `$SI_ROOT/practice/decimal-scans`. The builder excludes the templates of all 1,048,576 earlier questions. It groups remaining prompts by source file and exact number of operations, ranks each side within each group and samples complete pairs up to a maximum of 262,144 pairs. A template can enter only one group. Each group therefore contributes equally to both sides. The verifier reads back the stored tokens, repeats the selection and calculations, checks for duplicates and protected questions and saves `$SI_ROOT/audit/practice-decimal.json`.

For a separate continuation use `tiny_decimal_plain` and `tiny_integer_plain`, or the corresponding `_named` versions, according to the earlier development result. The two matched runs start from the same parent. After their online math evaluations are verified, run `python -m climb.decimal_scores h-integer h-decimal`. The diagnostic partitions the development questions by written quantity markers. A match can reflect wording, for instance “quarter” in a time expression. It does not mean that solving the question requires decimal arithmetic. The interaction is the accuracy difference on prompts with markers minus that on all other prompts. The intervals resample questions within each subset.

After the unfiltered comparison, run `python -m climb.decimal_scores h-integer h-decimal --exclude-similar` to repeat the analysis with the same question IDs excluded as in the other math sensitivity checks. This second breakdown was added after inspecting the first results. The export checks the identity of both model evaluations, the group definition, and the screening receipt. Read the `filtered` column of `fractions.csv` before comparing counts.

### How training sequences share an update

The optional `--transpose-rows` setting changes which 64 sequences arrive in the same update. It never splits a sequence or changes its last label. It uses complete groups of 64 updates within one data phase and the constant part of the learning-rate schedule. Each optimizer update still sees 131,072 input positions except for the common partial update at the end.

Run the input audit after preparing the B stream, G08 metadata and `climb.spikes scan`. It compares every input, lookahead token, masked label and row index against the underlying file. The order digest and first step of each group go to W&B. For a resumed run, include the same flag. The inputs for any step are a deterministic function of its index.

```bash
CUDA_VISIBLE_DEVICES="" python -m climb.row_study inputs
python -m climb.pretrain --name i01-rows-73m-500m --recipe quota --group row-order --micro 16 --dynamic-muon --lr 0.0048 --muon-lr 0.0024 --transpose-rows
python -m climb.choices --source i01-rows-73m-500m --suite dev
python -m climb.paired dev g08-rates-73m-500m-dev i01-rows-73m-500m-dev
python -m climb.paired text g08-rates-73m-500m i01-rows-73m-500m
CUDA_VISIBLE_DEVICES="" python -m climb.verify --online i01-rows-73m-500m
CUDA_VISIBLE_DEVICES="" python -m climb.verify_eval --online i01-rows-73m-500m-dev
CUDA_VISIBLE_DEVICES="" python -m climb.row_study compare
```

The last command needs both pretraining and development histories verified online, including the ordinary G08 control. It compares the initial 100 updates, the two groups containing the largest earlier spikes, all 3,264 rearranged updates and the final scores. This data-order experiment does not affect the longer model selection.

### One more 500M positions from a trained model

The optional J experiments require verified extended pools and the H01 token file. The first command finds whole documents of exactly the same length and source. A subset-sum calculation completes each quota without trimming a document. The second verifies the identity of every matched pair against the parent stream, checks all document boundaries and runs the evaluation-overlap audit. The third samples corresponding 64-token windows and checks them against H01, including a control for which every window must occur.

```bash
CUDA_VISIBLE_DEVICES="" python -m climb.matched_streams
CUDA_VISIBLE_DEVICES="" python -m climb.matched_streams --verify
CUDA_VISIBLE_DEVICES="" python -m climb.new_passages
CUDA_VISIBLE_DEVICES="" python -m climb.spans --widths 16 32 64 --streams repeat-500000000-1337 fresh-500000000-1337
```

Continue only from a verified extended pretraining checkpoint. `--start-from` takes the weights and resets both optimizers and their schedule. `--resume` recovers the optimizer state within an interrupted experiment. Both J runs read 500M positions in addition to H01's 2.5B. Keep the original H01 execution options and use a quarter of its peak rates. For example, if H01 used five residual blocks, fused routing, combined projections, AdamW at 0.0048 and Muon at 0.0024, use the following commands.

```bash
python -m climb.pretrain --name j01-repeat-73m-500m --recipe repeat --group continuation --start-from h01-mix-73m-2500m --micro 16 --dynamic-muon --pack-projections --lr 0.0012 --muon-lr 0.0006 --cooldown 0.4 --attn-res-blocks 5 --route-kernel
python -m climb.pretrain --name j02-fresh-73m-500m --recipe fresh --group continuation --start-from h01-mix-73m-2500m --micro 16 --dynamic-muon --pack-projections --lr 0.0012 --muon-lr 0.0006 --cooldown 0.4 --attn-res-blocks 5 --route-kernel
```

For an ordinary H01 remove both `--attn-res-blocks 5` and `--route-kernel`. The script checks the parent receipt, schedule, data digests, exact paired layout and execution flags. Run the same text and development comparisons as above. When filtering exact overlaps, include `extended-2500000000-1337`, `repeat-500000000-1337` and `fresh-500000000-1337` on **both sides** of each comparison, plus the original three pilots. Use one `--extra-stream` per additional stream on the paired choice evaluator or give the full list to `--streams` on the text sensitivity check. These controls and the selection rule are in [the study plan](PROTOCOL.md#learning-from-500m-familiar-or-fresh-positions).

### Selecting the two specialist branches

Run `CUDA_VISIBLE_DEVICES="" python -m climb.shortlist released` or replace `released` by a pretraining run name. Run this after verifying the post-training histories, their science or math development measurements and the text comparisons. The script walks the entire chain back to the requested parent and stops at any other pretraining checkpoint. It reads development results only. It lists every candidate with a reason for any timing-only exclusion.

For joint use, retain the science model with the least text loss increase among those within one percentage point of the top science mean. The highest-scoring science model is also identified separately. On math, sort by OpenMath development correct answers and then by GSM8K development correct answers. Lower text loss and a stable name order break exact ties. Add `--save` to write the verified choices to `$SI_ROOT/audit/shortlist` for use with `climb.blend` and `climb.joint`. It records extra positions, labels, generation and replay through all fitted stages, excluding the common parent.

The shortlist is separate from the official evaluation. Use a single `climb.selection freeze` receipt covering the final roles after all development comparisons.

### Change the quantities in a familiar problem

Prepare both styles after the first 262,144 practice questions. The build uses the same pinned sources, four-operator grammar and order. Every additional pool is aligned to the original one, including its prompt boundaries, labels and sequence lengths. An ineligible question keeps its original version. Check the verified fraction of distinct substitutions against the threshold in [the plan](DOWNSTREAM.md#changing-only-the-numbers-in-practice-problems).

```bash
CUDA_VISIBLE_DEVICES='' python -m climb.number_build
CUDA_VISIBLE_DEVICES='' python -m climb.number_build --verify
CUDA_VISIBLE_DEVICES='' python -m climb.number_match plain
CUDA_VISIBLE_DEVICES='' python -m climb.number_match named
```

All three training arms use the common prefix `equations*8,agreed*4,rephrased_equations*4`. For the plain style, append the following pools in order. Substitute `named` for `plain` throughout if the development comparison prefers labels.

| Run | Additional pools |
|---|---|
| h-tiny-repeat | `tiny_plain*4` |
| h-tiny-numbers | `tiny_plain,tiny_number1_plain,tiny_number2_plain,tiny_number3_plain` |
| h-tiny-fresh | `tiny_plain,tiny_more_plain` |

Prepare the unused problem pairs after the extended training files and the integer and decimal practice pools. Keep all questions and completions local. The two checks repeat selection, compare both prompts to protected items and check the actual pretraining files for exact matches.

```bash
CUDA_VISIBLE_DEVICES='' python -m climb.number_pairs
CUDA_VISIBLE_DEVICES='' python -m climb.number_pairs --verify
```

After verifying the three math fits online, check the matched training plans with the chosen style. The diagnostic uses 1,024 pairs and a greedy budget of 512 per question. Allow time for the W&B summaries to appear before the final CPU check.

```bash
CUDA_VISIBLE_DEVICES='' python -m climb.number_match plain --completed
python -m climb.number_eval h-tiny-repeat
python -m climb.number_eval h-tiny-numbers
python -m climb.number_eval h-tiny-fresh
CUDA_VISIBLE_DEVICES='' python -m climb.number_eval compare
```

Each paired draw samples entire problems, preserving the original and changed question together across both models. The unchanged answer rate is conditional on two parseable answers. The other accuracy rates count missing answers as wrong. None of these diagnostic scores enter selection.

For a separate quality check, run `CUDA_VISIBLE_DEVICES='' python -m climb.number_review` locally. It draws 64 changed examples with distinct templates and shows the two possible quantities in random order, without revealing either answer key. Save an ordered JSON array of 64 pairs of independent answers. Use `null` for an unclear or impossible problem. Use `python -m climb.number_review --answers YOUR_FILE` to compare the saved answers to both sets of labels. The review is descriptive and independent of selection. Keep its inputs and answers private.

### Follow the five development checkpoints through H01

After the H01 run, its four snapshot evaluations and final science evaluation have been verified online, run `CUDA_VISIBLE_DEVICES='' python -m climb.trajectory`. The report rechecks the training journal, frozen checkpoint hashes and question-level results. The five categories describe changes in correctness at the saved checkpoints. A switch between two different wrong answers counts as staying wrong.

After verifying both continuations and their science scores, rerun with `--continuations`. The script compares both branches to H01 and to each other. Each continuation's lifetime input position count and loop hours include H01 once. The resulting `audit/trajectory.json` records which continuation, if any, qualifies for additional fitting under [the fixed rule](PROTOCOL.md#learning-from-500m-familiar-or-fresh-positions). Rebuild the report and figures to include these comparisons.

### Confirm the finalists across parents

After both continuations, use the result of `python -m climb.trajectory --continuations` to decide whether to prepare a second scratch family. Complete the specialist comparisons, save each shortlist and score the three blends for each included parent before recording the finalists.

```bash
CUDA_VISIBLE_DEVICES='' python -m climb.finalists
```

This checks the saved shortlists and coefficients against the verified development results. It prints an evaluation preview command and saves the selection under `$SI_ROOT/audit/finalists.json`. The two challengers have the same weights for both suites. The additional math and science specialists are diagnostic comparisons. Both math specialists and the public checkpoint's science specialist have received chat training. Score the scratch science specialist on the multiple-choice suite alone.

Review the preview and add the planned diagnostic controls with distinct role names. Use `climb.selection freeze` in place of `climb.selection preview` with the same entries, and retain both receipt digests before scoring the test suites.

```bash
CUDA_VISIBLE_DEVICES='' python -m climb.finalists --check
```

This last check reads the frozen slate and confirms every required role. It can be repeated after the tests. The separate `climb.selection check` also requires completed and verified test evaluations.

### Timing the extra text replay during arithmetic training

The optional `--replay-graph` flag applies only with a positive `--retain-kl` weight. The ordinary supervised backward pass comes first. The saved graph adds the text gradients to that update. Each GPU graph reads the current weights and uses fresh input arrays. A separate graph handles batches with boundaries inside a row. Both forms use 512-token rows, which fit in the model's local attention window. The first two occurrences of each form run eagerly. A restart warms up again. No graph state goes into the saved model.

For the paired prefix measurement, run both of these in the same environment. Add `--route-kernel` to both commands for the five-block parent. Its measurement uses `equations*2,agreed,rephrased_equations,tiny_named` instead of the small original math pool and substitutes `d01-attnres-73m-500m` for the parent.

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True python -m climb.fit --name profile-b01-kl-ref --method math --source b01-token-73m-500m --lr 0.0002 --pools 'gsm*2,gsm_aug,math_aug' --profile-steps 56 --batch-tokens 12288 --loss-kernel --flat-fit --retain-kl 0.5
PYTORCH_ALLOC_CONF=expandable_segments:True python -m climb.fit --name profile-b01-kl-var --method math --source b01-token-73m-500m --lr 0.0002 --pools 'gsm*2,gsm_aug,math_aug' --profile-steps 56 --batch-tokens 12288 --loss-kernel --flat-fit --retain-kl 0.5 --replay-graph
CUDA_VISIBLE_DEVICES='' python -m climb.fit_profile profile-b01-kl-ref profile-b01-kl-var --online
```

Compare identical steps, labels, task loss, KL and gradient norms. Allow time for W&B to index both histories before the last command. The reported throughput uses supervised input positions. The extra replay work on each side is 2,048 input positions and 256 sampled predictions per update on the adapting model and its frozen parent. The test runs discard their weights.

### Check the overlap of science prompts before test scoring

```bash
CUDA_VISIBLE_DEVICES='' python -m climb.near_science
CUDA_VISIBLE_DEVICES='' python -m climb.near_science --verify
```

The first command can use cached teaching data. The second starts from the source files. The audit compares only the question and supporting text on the held-out side. Both passes must produce the same training digests and flagged item indices. See the [sensitivity plan](DOWNSTREAM.md#similar-science-questions-and-passages).

After the complete frozen comparison, `python -m climb.scoreboard` also reports the paired results after dropping the common set of detected overlaps. The dashboard's final sample selector switches between the full comparison and these secondary estimates for both challengers. The corresponding columns in `data/final_tests.csv` begin with `filtered_`. The main table always includes the entire evaluation set.

### Holding the data proportions fixed at 500M

K01 uses the same architecture and training schedule as G09, with one fifth of the realized H01 tokens in each source and phase. Run these commands after packing H01 and preparing the protected prompts. The commands leave both sets of original source pools in place.

```bash
CUDA_VISIBLE_DEVICES="" python -m climb.long_mix --tokens 500000000
CUDA_VISIBLE_DEVICES="" python -m climb.spans --widths 16 32 64 --streams extended-500000000-1337
CUDA_VISIBLE_DEVICES="" python -m climb.reproduce --screen --matched
python -m climb.pretrain --name k01-mix-73m-500m --tokens 500000000 --recipe extended --group scale --micro 16 --dynamic-muon --pack-projections --save-every 250 --eval-every 500 --lr 0.0048 --muon-lr 0.0024 --attn-res-blocks 5 --route-kernel --cooldown 0.1
```

The matched verification includes the checks in `--extended`. With `--rebuild` it also repacks the 500M file in the isolated build. Use both extended streams in addition to the three pilot streams when checking K01's paired sensitivity. For example, use `--clean --extra-stream extended-2500000000-1337 --extra-stream extended-500000000-1337` for the development questions. Use `--streams baseline-500000000-1337 quota-500000000-1337 curated-clean-500000000-1337 extended-2500000000-1337 extended-500000000-1337` for text loss. [The plan](PROTOCOL.md#matching-the-extended-recipe-at-500m) specifies the development comparisons with G09 and H01.

### Isolating the effect of cooldown

For the [prefix experiment](PROTOCOL.md#how-much-is-the-first-long-run-checkpoint-missing-from-cooldown), preserve the completed step 3,500 checkpoint while it is still the latest saved file. The first command checks the optimizer state and journal, then creates hard links on the same filesystem. It refuses a different step. After the long run finishes, replay from those links with the original horizon, then with the shorter one. The benchmark processes exit without saving replacement model weights.

```bash
CUDA_VISIBLE_DEVICES='' python -m climb.horizon pin h01-mix-73m-2500m 3500
python -m climb.bench --source prefix-h01-mix-73m-2500m-3500 --micro 16 --dynamic-muon --route-kernel --pack-projections --warmup 0 --measure 500 --name prefix-control --schedule-steps 19074
python -m climb.bench --source prefix-h01-mix-73m-2500m-3500 --micro 16 --dynamic-muon --route-kernel --pack-projections --warmup 0 --measure 500 --name prefix-cooldown --schedule-steps 4000
CUDA_VISIBLE_DEVICES='' python -m climb.horizon compare h01-mix-73m-2500m prefix-control prefix-cooldown --online
```

The final check reads each logged learning rate, compares label counts and positions to the original journal, checks W&B and bootstraps paired validation windows. The reported loss difference is the shortened schedule minus the original schedule. The two replays each include 65,536,000 input positions already seen by the longer run. Count this compute separately from the training of any contender.

### Forecasting which updates will exceed the clipping threshold

See the [prospective H01 rule](PROTOCOL.md#can-batch-contents-predict-future-gradient-clipping). The prediction command reads the packed tokens and public receipts only. It checks the ordered list of predicted step numbers and the per-update counts against [the frozen digests](clip_predictions.json). No token ID or document text is retained. The scoring command requires H01’s completed W&B verification and checks each input position and supervised count against the corresponding training step.

```bash
CUDA_VISIBLE_DEVICES="" python -m climb.clip_warning predict
CUDA_VISIBLE_DEVICES="" python -m climb.clip_warning score
```

The primary row uses either condition. The separate document and token rows overlap, so use the row for both conditions when computing their union. A norm of exactly one counts as an update within the limit.

### Replaying an affected group from identical saved weights

The [local experiment](PROTOCOL.md#restarting-immediately-before-the-two-spikes) requires G09, its snapshots at 820 and 1,205 and its verified training receipt. Each 64-update window has two unchanged controls and one treatment. Only the treatment changes which rows share an update. No replay supplies a checkpoint for later training. The CPU check reconstructs each row with its lookahead target under both orders.

```bash
CUDA_VISIBLE_DEVICES='' python -m climb.window_replay inputs
for prefix in 0820 1205
do
    first=$((10#$prefix + 1))
    for run in first spread second
    do
        order=same
        if test "$run" = spread; then order=transpose; fi
        python -m climb.bench --source "snapshot-g09-routed-73m-500m-$prefix" \
            --micro 16 --dynamic-muon --route-kernel --pack-projections \
            --warmup 0 --measure 64 --schedule-steps 3815 \
            --name "window-$first-$run" --window-order "$order"
    done
done
CUDA_VISIBLE_DEVICES='' python -m climb.window_replay local
CUDA_VISIBLE_DEVICES='' python -m climb.window_replay online
```

Both checks compare the original G09 history and initial optimizer state, all rows, the label count of each update, learning rates, validation block totals and the execution settings. The online mode additionally checks each W&B history after synchronization. The paired validation differences use the first unchanged replay as their reference. See `$SI_ROOT/audit/window-replay` for the results.

### Combining row transposition with five residual blocks

I01 improved all four losses over G08, by 0.01526 nats on average. This triggered the [additional 500M comparison](PROTOCOL.md#does-the-batching-improvement-transfer-to-the-stronger-500m-architecture). After the audited I01 permutation and G09 are available, the only change to the G09 training command besides identifiers and diagnostic snapshots is `--transpose-rows`.

```bash
python -m climb.pretrain --name l01-rows-routed-73m-500m --recipe quota --group row-order --micro 16 --dynamic-muon --lr 0.0048 --muon-lr 0.0024 --attn-res-blocks 5 --route-kernel --pack-projections --transpose-rows
python -m climb.choices --source l01-rows-routed-73m-500m --suite dev
CUDA_VISIBLE_DEVICES='' python -m climb.verify --online l01-rows-routed-73m-500m
CUDA_VISIBLE_DEVICES='' python -m climb.verify_eval --online l01-rows-routed-73m-500m-dev
```

Compare both G09 and I01 to L01 with the standard paired text and development commands. The dashboard group **Batching and architecture** shows the four matched learning curves once they are available. The execution paths also differ between the two architectures. Check the timing of each run alongside its score.

After the four text evaluations and online checks, run `CUDA_VISIBLE_DEVICES='' python -m climb.confirm_order`. It rechecks the order fingerprint, per-step predictions, label totals in all 51 transposed groups, learning rates and control settings. It writes `$SI_ROOT/audit/order-confirmation.json`, including the paired difference between the order effects on the two architectures. The comparison uses the same bootstrap samples for all four models.

### Repeating the selected specialist recipes on a continuation

If either continuation qualifies under the original development rule, finish the H01 specialist comparison and save its shortlist. The following commands read the verified ranking, recheck H01's shortlist and print the settings to use on the winning continuation. They carry over any intermediate math fits, their order, the selected learning rates, pool repetitions, retention objective, replay mode and sampling settings.

```bash
CUDA_VISIBLE_DEVICES="" python -m climb.trajectory --continuations
CUDA_VISIBLE_DEVICES="" python -m climb.shortlist h01-mix-73m-2500m --save
CUDA_VISIBLE_DEVICES="" python -m climb.transfer
```

To run one printed stage on the GPU, use `python -m climb.transfer --run j-science-1` or `python -m climb.transfer --run j-math-1`. Follow dependencies in the printed order. If the selected recipe includes a second or third math stage, apply each to its own transferred predecessor. Evaluate each stage on the same development tasks and held-out text as its counterpart. Verify training and evaluation histories online. Then run `CUDA_VISIBLE_DEVICES="" python -m climb.transfer --check` to compare the full configurations and ancestry across the two parents. The output receipt is `$SI_ROOT/audit/transfer.json`.

Use the ordinary shortlist and joint selection procedure for the continuation. A retention loss always uses the immediate input model for that stage. The parent weights change, and on-policy samples can also change. The result measures whether the selected recipes transfer to this continuation.

### Sharing the device

The optimizer step spans 64 full sequences of 2,048 input tokens until the final partial update. Use a checkpoint replay to test memory settings. Make a separate folder with hard links to `training.json` and the atomically saved `latest.pt` while the source is paused. Using the name `snapshot-j02-fresh-73m-500m-0335`, we restored the optimizer, data cursor and weights at step 335 for these measurements.

```bash
SRC=snapshot-j02-fresh-73m-500m-0335
OPTS=(--source "$SRC" --dynamic-muon --route-kernel --pack-projections --warmup 4 --measure 20)
PYTORCH_ALLOC_CONF=expandable_segments:True python -m climb.bench "${OPTS[@]}" --micro 8 --name bench-j02-m8
PYTORCH_ALLOC_CONF=expandable_segments:True,per_process_memory_fraction:0.89 python -m climb.bench "${OPTS[@]}" --micro 16 --name bench-j02-m16
PYTORCH_ALLOC_CONF=expandable_segments:True,per_process_memory_fraction:0.81 python -m climb.bench "${OPTS[@]}" --micro 16 --name bench-j02-m16-mlp --recompute-mlp
CUDA_VISIBLE_DEVICES="" python -m climb.paired_replays bench-j02-m8 bench-j02-m16 --online
CUDA_VISIBLE_DEVICES="" python -m climb.paired_replays bench-j02-m16 bench-j02-m16-mlp --online
```

The first replay shared the GPU with another workload. The last two ran after it released memory. Each replay discards the new weights. The memory fractions above are ceilings for the caching allocator in the pinned PyTorch build. Allow space for CUDA, the display driver and other applications. Measure the time per step along with the memory use.

`--recompute-mlp` checkpoints only the gated feed-forward modules. The alternatives are the ordinary compiled loss and `--activation-budget`, which delegates the decision of which intermediate tensors to recompute to PyTorch. The budget sets a fraction of the compiler's default activation budget. The backward pass may need much more memory than the saved tensors. We tried 0.55 in a disposable copy during the shared period and interrupted it inside the first backward pass under memory pressure. That attempt has no measured throughput.

We resumed J02 from the saved optimizer state with the original 16 × 4 batch and the usual compiled loss. The replay commands above leave that checkpoint alone. The shells for the restart and subsequent large-batch experiments set the allocator as follows.

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True,per_process_memory_fraction:0.89
python -m climb.pretrain --name j02-fresh-73m-500m --recipe fresh --group continuation --start-from h01-mix-73m-2500m --micro 16 --dynamic-muon --pack-projections --lr 0.0012 --muon-lr 0.0006 --cooldown 0.4 --attn-res-blocks 5 --route-kernel --resume
```

The allocator setting is an environment variable. It is recorded here separately from the W&B launch configuration. The restart uses the original run ID. The new journal continues at step 336. A run finishing without a pause needs no restart command.

### Rank your own answers offline

An exported bundle can answer a multiple-choice question by scoring each supplied ending. The prompt and scoring use the same code as the development evaluator. The command accepts no answer key, logs no metrics and reads no benchmark files. Pass `--device cuda` for the benchmark's BF16 arithmetic, or use the default FP32 CPU path. Use the folder where you exported the model.

```bash
python -m climb.portable rank bundles/a01-si1-73m-500m "Which instrument measures temperature?" "a thermometer" "a compass" "a ruler"
python -m climb.portable rank --support "Mina built a stone wall and used cedar for the roof." bundles/a01-si1-73m-500m "Which material did Mina use for the roof?" "glass" "tin" "cedar"
```

The first choice uses total log likelihood, the scoring rule for ARC-Easy and SciQ. The second uses log likelihood per character, the rule for ARC-Challenge. A higher score is better. The scores describe how the model completes the prompt and are not calibrated probabilities of correctness. The interactive command rejects inputs that would require truncating the prompt.

### A second initialization for the tuned recipes

The extra 500M runs keep the token streams fixed and change the model seed. K02 repeats K01, G11 repeats G08, and G12 repeats G09. The two saved G09 snapshots used for local replays are unnecessary for G12.

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True,per_process_memory_fraction:0.89
python -m climb.pretrain --name k02-mix-73m-500m --recipe extended --group replicate --seed 7331 --data-seed 1337 --tokens 500000000 --micro 16 --dynamic-muon --lr 0.0048 --muon-lr 0.0024 --attn-res-blocks 5 --route-kernel --pack-projections
python -m climb.pretrain --name g11-rates-73m-500m --recipe quota --group replicate --seed 7331 --data-seed 1337 --tokens 500000000 --micro 16 --dynamic-muon --lr 0.0048 --muon-lr 0.0024
python -m climb.pretrain --name g12-routed-73m-500m --recipe quota --group replicate --seed 7331 --data-seed 1337 --tokens 500000000 --micro 16 --dynamic-muon --lr 0.0048 --muon-lr 0.0024 --attn-res-blocks 5 --route-kernel --pack-projections
```

For each run, score science development, compute the paired text and development differences, and verify both W&B logs. Use A02 against K02, B02 against G11, G11 against G12 and G12 against K02. These are development-only replications.

```bash
CUDA_VISIBLE_DEVICES='' python -m climb.replication --through extended  # A → 19 sources
CUDA_VISIBLE_DEVICES='' python -m climb.replication --through rates     # adds B → tuned B
CUDA_VISIBLE_DEVICES='' python -m climb.replication                     # all four comparisons
```

The script checks data, weight and evaluation digests, training settings and per-step labels, positions and rates. The seed comparison in the dashboard includes each verified result. The file `data/seed_pairs.csv` lists the individual changes for seeds 1337 and 7331 and paired intervals for their average. The numbered comparisons in `data/interventions.csv` retain the original single-seed estimates for comparison.

### Solution length and question wording

The [paired study](DOWNSTREAM.md#do-short-solutions-have-the-same-effect-across-question-styles) uses 70,591 training examples per model. It changes the type of solution independently for the original GSM8K training questions (included twice) and a separate collection of rephrasings. All eight fits are listed here, including the compact H01 recipe. Keep the original seed, label masks and order of the source arguments.

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True python -m climb.fit --name r06-math-full --method math --source released --lr 0.00001 --pools 'gsm*2,agreed,rephrased,gsm_aug,stories,orca' --retain-kl 1 --loss-kernel --flat-fit --replay-graph
PYTORCH_ALLOC_CONF=expandable_segments:True python -m climb.fit --name r03-math --method math --source released --lr 0.00001 --pools 'equations*2,agreed,rephrased,gsm_aug,stories,orca' --retain-kl 1 --loss-kernel --flat-fit --replay-graph
PYTORCH_ALLOC_CONF=expandable_segments:True python -m climb.fit --name r07-math-rewrites --method math --source released --lr 0.00001 --pools 'gsm*2,agreed,rephrased_equations,gsm_aug,stories,orca' --retain-kl 1 --loss-kernel --flat-fit --replay-graph
PYTORCH_ALLOC_CONF=expandable_segments:True python -m climb.fit --name r05-math --method math --source released --lr 0.00001 --pools 'equations*2,agreed,rephrased_equations,gsm_aug,stories,orca' --retain-kl 1 --loss-kernel --flat-fit --replay-graph
PYTORCH_ALLOC_CONF=expandable_segments:True python -m climb.fit --name h01-math-full --method math --source h01-mix-73m-2500m --lr 0.0002 --pools 'gsm*2,agreed,rephrased,gsm_aug,stories,orca' --loss-kernel --flat-fit --route-kernel
PYTORCH_ALLOC_CONF=expandable_segments:True python -m climb.fit --name h01-math-originals --method math --source h01-mix-73m-2500m --lr 0.0002 --pools 'equations*2,agreed,rephrased,gsm_aug,stories,orca' --loss-kernel --flat-fit --route-kernel
PYTORCH_ALLOC_CONF=expandable_segments:True python -m climb.fit --name h01-math-rewrites --method math --source h01-mix-73m-2500m --lr 0.0002 --pools 'gsm*2,agreed,rephrased_equations,gsm_aug,stories,orca' --loss-kernel --flat-fit --route-kernel
PYTORCH_ALLOC_CONF=expandable_segments:True python -m climb.fit --name h01-math-compact --method math --source h01-mix-73m-2500m --lr 0.0002 --pools 'equations*2,agreed,rephrased_equations,gsm_aug,stories,orca' --loss-kernel --flat-fit --route-kernel
```

Score each model with `climb.math_eval` on both development suites, `dev` and `proxy`, and run `climb.paired text` against the parent. Verify each training and evaluation history online. The analysis reads only the completed development scores and checks all training prompts. The study uses both the original item counts and a second set of comparisons excluding prompts with similar wording.

```bash
CUDA_VISIBLE_DEVICES='' python -m climb.explanations released
CUDA_VISIBLE_DEVICES='' python -m climb.explanations h01-mix-73m-2500m
```

The files in `$SI_ROOT/audit/explanations` give changes in fractions correct, with a common bootstrap draw for all four arms within each task and parent. The effect of shortening one source averages over the two settings for the other source. The two parents use different training settings.

### Splitting eight answers across several visits

The [online math comparison](DOWNSTREAM.md#how-often-should-the-learner-revisit-a-question) holds the number of generated **answers** fixed. It allows the number of generated tokens and the number of tokens used for learning to change. Use the same four audited pools, seed, BF16 storage and sampling settings for all four runs.

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True
python -m climb.policy --name r-online-32k --source released --cache bf16 --minimum 32 --count 32768 --pools gsm,agreed,orca,gsm_aug
python -m climb.policy --name r-visit-two --source released --cache bf16 --minimum 32 --count 16384 --pools gsm,agreed,orca,gsm_aug --draws 2 --width 256 --epochs 4
python -m climb.policy --name r-visit-four --source released --cache bf16 --minimum 32 --count 16384 --pools gsm,agreed,orca,gsm_aug --draws 4 --width 128 --epochs 2
python -m climb.policy --name r-visit-eight --source released --cache bf16 --minimum 32 --count 16384 --pools gsm,agreed,orca,gsm_aug --draws 8 --width 64 --epochs 1
```

In this command, `--count` gives the number of distinct prompts in one pass. A later pass shuffles their length buckets, samples fresh completions and continues the same optimizer and schedule. With the default single pass, earlier runs keep exactly the same questions and order.

Run both math development evaluations, paired text evaluation, and the online training and evaluation checks for each checkpoint. Then run the following check on CPU.

```bash
CUDA_VISIBLE_DEVICES='' python -m climb.visits
```

This regrades archived attempts, checks that questions recur the correct number of times, and counts distinct questions that produced a mix of correct and incorrect attempts at least once. The middle condition and the 32,768-question run both use four samples per visit. `visits.csv` in the offline report shows their total work and scores alongside the other two groups. The optional longer run has a separate budget and stays out of this table.

### Time recorded and time between updates

For the extended arithmetic fits (the TinyGSM, retention, integer and decimal comparisons) add `--save-every 2000` to the training commands. We chose this interval before those fits after a checkpoint at step 1,000 of the short solution study coincided with a 48-second pause. The default interval remains 500 steps. A nondefault interval is included in the W&B configuration and in the recipe for transfer to J. Both settings save the final model. The learner takes the same planned optimizer steps in each case.

The report's `effort.csv` groups training stages with verified W&B histories and saved checkpoints. Active seconds sum the recorded time inside training steps. They exclude checkpoint writes and evaluations. Generated tokens in online training and inputs for the retention loss have their own columns. Some sampled answers also appear in training inputs. The energy counter covers a separate set of time intervals, can include other work on the same card and excludes gaps above 30.1 seconds. Runs lacking a pair of energy measurements count toward the active time. The combined energy column sums the available measurements. Standalone speed tests, discarded short replays and failed launches are outside this table.

### Science ranking with and without the extra answer loss

Keep the existing one-pass retention models for the published and H01 parents. Fit the other six models in the [comparison](DOWNSTREAM.md#does-predicting-the-right-answer-help-beyond-ranking-the-options) from the same two parents.

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True
python -m climb.fit --name r-rank-only --method science --source released --lr 0.00002 --pools 'arc_easy,arc_challenge,sciq,obqa,qasc' --retain-kl 2 --positive-weight 0 --epochs 1
python -m climb.fit --name r-rank-twice --method science --source released --lr 0.00002 --pools 'arc_easy,arc_challenge,sciq,obqa,qasc' --retain-kl 2 --positive-weight 0.4 --epochs 2
python -m climb.fit --name r-rank-only-twice --method science --source released --lr 0.00002 --pools 'arc_easy,arc_challenge,sciq,obqa,qasc' --retain-kl 2 --positive-weight 0 --epochs 2
python -m climb.fit --name h-rank-only --method science --source h01-mix-73m-2500m --lr 0.00005 --pools 'arc_easy,arc_challenge,sciq,obqa,qasc' --retain-kl 2 --positive-weight 0 --epochs 1 --route-kernel
python -m climb.fit --name h-rank-twice --method science --source h01-mix-73m-2500m --lr 0.00005 --pools 'arc_easy,arc_challenge,sciq,obqa,qasc' --retain-kl 2 --positive-weight 0.4 --epochs 2 --route-kernel
python -m climb.fit --name h-rank-only-twice --method science --source h01-mix-73m-2500m --lr 0.00005 --pools 'arc_easy,arc_challenge,sciq,obqa,qasc' --retain-kl 2 --positive-weight 0 --epochs 2 --route-kernel
```

Run the usual science development and text measurements for each model. Verify the training and development histories online. Run the following paired analysis after all four models from the corresponding parent are available.

```bash
CUDA_VISIBLE_DEVICES='' python -m climb.ranking_study released
CUDA_VISIBLE_DEVICES='' python -m climb.ranking_study h01-mix-73m-2500m
```

The check matches each group’s schedule, recorded task loss and prediction hashes. It resamples the same questions across the four models using 10,000 draws and seed 44019. The two tables in the offline report are `ranking.csv` and `ranking_effects.csv`. Changes are accuracy fractions. The ARC diagnostic averages ARC-Easy and normalized ARC-Challenge equally, with no SciQ component.

### Did more answers finish or did the model correct its mistakes?

`math_changes.csv` in the report counts every transition between a missing prediction, an answer scored wrong and one scored correct. The rows compare verified development evaluations. They use the full paired set, even when an additional version of the comparison filters overlapping prompts. A missing prediction has no usable answer under the scoring parser. In each row, subtract correct-to-missing from missing-to-correct to get `net_missing`. The analogous calculation for wrong answers yields `net_wrong`. Their sum is the net gain in the number of correct answers. These counts describe two sets of responses to the same questions. They cannot say why the answers changed.

### Reversing the order of two math lessons

For the [order study](DOWNSTREAM.md#which-lesson-should-come-last), add `--record-order --save-every 2000` to each TinyGSM run from its first update. The order option records a digest of the source, record index, epoch and batch boundaries. This is separate from the training data digests. Verification rebuilds the full order before checking each logged step. Distinct corpus names use different digests even where changed digits preserve every token position. The `number_match` analysis checks that latter relationship separately.

Here is the sequence for the fresh-problem model with plain traces. If a different variant wins on your development results, adjust the source for the first two commands and the last command's pool list to match its arithmetic stage exactly. Keep the peak learning rate at 0.00005 for the worked solutions and 0.0002 for arithmetic practice in either order. Each command starts a fresh optimizer.

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True
python -m climb.fit --name h-full-last --method math --source h-tiny-fresh --lr 0.00005 --pools 'gsm*2,agreed,rephrased,gsm_aug,stories,orca' --loss-kernel --save-every 2000 --record-order --flat-fit --route-kernel
python -m climb.fit --name h-short-last --method math --source h-tiny-fresh --lr 0.00005 --pools 'equations*2,agreed,rephrased_equations,gsm_aug,stories,orca' --loss-kernel --save-every 2000 --record-order --flat-fit --route-kernel
python -m climb.fit --name h-full-first --method math --source h01-mix-73m-2500m --lr 0.00005 --pools 'gsm*2,agreed,rephrased,gsm_aug,stories,orca' --loss-kernel --save-every 2000 --record-order --flat-fit --route-kernel
python -m climb.fit --name h-practice-last --method math --source h-full-first --lr 0.0002 --pools 'equations*8,agreed*4,rephrased_equations*4,tiny_plain,tiny_more_plain' --loss-kernel --save-every 2000 --record-order --flat-fit --route-kernel
```

Complete the development evaluations, comparisons with the parent on held-out text and online verification for each fit. Run `CUDA_VISIBLE_DEVICES='' python -m climb.lessons` to reconstruct the choice of practice data, check ancestry and compare the two pairs of identical lesson schedules. Reported inputs and targets per row refer to that stage only. To get the total training work of a two-stage recipe, add its predecessor's counts.

### How much does pretraining buy on arithmetic?

For the [matched arithmetic comparison](DOWNSTREAM.md#how-much-of-the-arithmetic-gain-requires-pretraining), use the style chosen on H01 with the initial 262,144 TinyGSM questions. We reuse that one fit. The remaining eight rows use the same optimizer schedule and training examples, apart from a fourfold rate reduction for the last public control. The untrained checkpoint is generated locally using A01’s settings and verified by regenerating each tensor. This is a new initialization, since we did not retain the original weights from before the first update.

Here is the first row with the plain style. Change `tiny_plain` to `tiny_named` throughout if the labeled solutions win on development. The `PARENTS` table in [arithmetic_ladder.py](arithmetic_ladder.py) lists the remaining names and sources. Use `--route-kernel` for the G09 and K01 fits. The last row, `r-practice-low`, uses `--lr 0.00005`.

```bash
CUDA_VISIBLE_DEVICES='' python -m climb.arithmetic_ladder --initialize
export PYTORCH_ALLOC_CONF=expandable_segments:True
python -m climb.fit --name zero-practice --method math --source bare-73m --lr 0.0002 --pools 'equations*2,agreed,rephrased_equations,tiny_plain' --loss-kernel --save-every 2000 --record-order --flat-fit
python -m climb.math_eval --source zero-practice --suite dev
python -m climb.math_eval --source zero-practice --suite proxy
python -m climb.paired text bare-73m zero-practice
CUDA_VISIBLE_DEVICES='' python -m climb.verify --online zero-practice
CUDA_VISIBLE_DEVICES='' python -m climb.verify_eval --online zero-practice-math-dev zero-practice-math-proxy
```

After all rows have verified, run `CUDA_VISIBLE_DEVICES='' python -m climb.arithmetic_ladder`. This checks the starting checkpoints, all optimizer steps and both evaluations. The report exports `arithmetic_ladder.csv`. A blank pretraining count on the public rows indicates an external training run. Use the paired math commands and the similar-question exclusions for adjacent contrasts. The report exports the separate comparison of lesson order as `lessons.csv`.

### Checking the two math retention pairs

After verifying both solution styles for the first arithmetic lesson and the retained fit for the winning style, run `CUDA_VISIBLE_DEVICES='' python -m climb.arithmetic_retention initial`. This requires science development evaluation on both members of the matched pair as well as both math evaluations. It uses verified development scores on the ordinary fits to reconstruct which lesson to compare.

Repeat with `expanded` after the three larger lessons and the retained winner. The script checks training order, parent, every optimizer step and extra text positions. The report writes `arithmetic_retention.csv`. Each row measures changes relative to H01 before any math training. Compare the two rows within a budget to isolate the additional text objective. `seconds` includes warmup and compilation inside steps. It excludes checkpoint writes and separate evaluations.

### Matching the cost of the first arithmetic lesson

Run `CUDA_VISIBLE_DEVICES='' python -m climb.practice_budget` after verifying the H01 fit with plain calculations. The planner reads counts alone. It subtracts one input position per example for the final token and finds whole numbers of repetitions for the three shared pools. The two resources are total input positions and the positions with supervised targets.

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True
python -m climb.fit --name h-math-common --method math --source h01-mix-73m-2500m --lr 0.0002 --pools 'equations*2,agreed,rephrased_equations' --loss-kernel --save-every 2000 --record-order --flat-fit --route-kernel
python -m climb.fit --name h-math-repeats --method math --source h01-mix-73m-2500m --lr 0.0002 --pools 'equations*11,agreed,rephrased_equations*7' --loss-kernel --save-every 2000 --record-order --flat-fit --route-kernel
```

Evaluate both fits on math development, OpenMath and held-out text as for the plain fit. After online verification run `CUDA_VISIBLE_DEVICES='' python -m climb.practice_budget --check`. The closest training counts are 36,933,086 inputs and 16,147,746 labels. The plain TinyGSM run used 37,700,067 and 15,758,074. Use the paired evaluations between the repeated control and the plain fit for the main comparison. See the [plan](DOWNSTREAM.md#could-we-spend-those-positions-on-the-existing-math-questions) for the two smaller comparisons.

### Full and grouped key and value heads with identical parameter counts

The [head allocation study](PROTOCOL.md#should-we-spend-the-same-parameters-on-more-key-and-value-heads) reallocates 7,864,320 parameters. The K models have two key/value heads, a 1,408-wide feed-forward layer and five residual blocks. The N models have eight key/value heads and a 1,152-wide feed-forward layer. All four have eight query heads, width 512 and 20 layers.

Run after preparing the same data, verified K control and environment used for K01. The following commands cover the first seed.

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True,per_process_memory_fraction:0.89 python -m climb.pretrain --name n01-fullkv-73m-500m --recipe extended --group heads --full-kv --seed 1337 --data-seed 1337 --tokens 500000000 --micro 16 --dynamic-muon --lr 0.0048 --muon-lr 0.0024 --attn-res-blocks 5 --route-kernel --pack-projections
python -m climb.paired text k01-mix-73m-500m n01-fullkv-73m-500m
python -m climb.choices --source n01-fullkv-73m-500m --suite dev
python -m climb.paired dev k01-mix-73m-500m-dev n01-fullkv-73m-500m-dev
CUDA_VISIBLE_DEVICES='' python -m climb.verify --online n01-fullkv-73m-500m
CUDA_VISIBLE_DEVICES='' python -m climb.verify_eval --online n01-fullkv-73m-500m-dev
CUDA_VISIBLE_DEVICES='' python -m climb.head_pairs --first
python -m climb.head_cache --pair 1 --batch 16 --capacity 512
python -m climb.head_cache --pair 1 --batch 128 --capacity 512
python -m climb.head_cache --pair 1 --batch 128 --capacity 2048
CUDA_VISIBLE_DEVICES='' python -m climb.head_cache --pair 1 --batch 16 --capacity 512 --verify
CUDA_VISIBLE_DEVICES='' python -m climb.head_cache --pair 1 --batch 128 --capacity 512 --verify
CUDA_VISIBLE_DEVICES='' python -m climb.head_cache --pair 1 --batch 128 --capacity 2048 --verify
```

To replicate with seed 7331, change K01 to K02, N01 to N02, the model seed to 7331 and `--pair 1` to `--pair 2`. Keep data seed 1337. After both seeds, omit `--first` so that `climb.head_pairs` checks both sets of training histories and recomputes paired intervals over common windows and questions for the two seeds together. The report exports the training results in `pretraining.csv`, the comparison as fullkv versus extended in `seed_pairs.csv` and the verified time and allocation measurements in `head_cache.csv`.

Each decode timing run takes one span per training document. The two models receive the same BF16 cache implementation and the same input tokens even if they predict different next tokens. We allocate the complete cache for all 20 layers. After prefill and eight warmup positions, decode 12 groups of 16 tokens with both models. Alternate which model goes first in each group and reverse the starting order for the second seed. Timings include the input copy and full argmax, and exclude prefix loading and graph capture. `grouped_speedup` equals elapsed full-head time divided by grouped-head time, minus one. This measures whole-model decoding for two allocations of the same weight budget. It cannot isolate cache bandwidth.

### An offline copy of a single model

The export directory from `climb.portable` can be turned into a self-contained model archive with Python inference code. It requires Python 3.12 and the PyTorch, NumPy, safetensors and tokenizers versions listed in the archive. No W&B login, training datasets, training checkpoint, internet access or repository checkout is needed for inference after installing dependencies.

```bash
CUDA_VISIBLE_DEVICES='' python -m climb.portable export h-tiny-plain --out "$SI_ROOT/exports"
CUDA_VISIBLE_DEVICES='' python -m climb.standalone "$SI_ROOT/exports/h-tiny-plain" "$SI_ROOT/h-tiny-plain.zip"
```

Extract the archive, enter its model directory and use `python run.py --help`. The archive has an explicit list of files, checks every file against its digest and never uploads the model. The inference modules use the same definitions as `climb.portable`. The default device is CPU. Use `--device cuda` for BF16. The source code license and model provenance are described separately in the archive.

### Comparing weaker retention coefficients

Apply the [decision rule](DOWNSTREAM.md#how-strong-should-the-reading-penalty-be) only after the large unpenalized fits and their 0.5 comparison are verified. Check the first row of `$SI_ROOT/audit/arithmetic_retention/expanded.json`. When `text_change` reaches 0.1, repeat that same retention command twice. Leave the replay graph, batches, seed and every other argument unchanged apart from the following fields.

| Name | `--retain-kl` |
|---|---:|
| h-retain-050 | 0.05 |
| h-retain-005 | 0.005 |

Evaluate each on both math development sets, science development and the four text domains. Use the large unpenalized fit as the reference. Run `CUDA_VISIBLE_DEVICES='' python -m climb.arithmetic_retention expanded --weaker` after verification. This checks the previously selected winner, histories and input hashes and requires identical replay settings. The `arithmetic_retention.csv` table includes all four coefficients once the checks pass.

### A combined model with a limit on text perplexity

This is the [separate development study](DOWNSTREAM.md#can-one-checkpoint-keep-its-ordinary-reading-ability) with H01. Use it only after freezing the official choices and checking the four arithmetic penalties. It reads the selection receipt and ignores all test scores.

Run `CUDA_VISIBLE_DEVICES='' python -m climb.reading`. If `reuse` is true, the three main combinations already answer this question. Otherwise, use the returned `science` and `math` identifiers as `SCI` and `MATH` and run these development evaluations.

```bash
base=h01-mix-73m-2500m
for w in 25 50 75
do
  name="reading-joint$w"
  CUDA_VISIBLE_DEVICES='' python -m climb.blend --name "$name" --base "$base" \
    --component "${SCI}=0.$w" --component "${MATH}=1"
  python -m climb.choices --source "$name" --suite dev
  python -m climb.math_eval --source "$name" --suite dev
  python -m climb.math_eval --source "$name" --suite proxy
  python -m climb.paired text "$base" "$name"
done
```

Verify the three blends using `climb.verify_blend --online` and their nine evaluations using `climb.verify_eval --online`. Run `CUDA_VISIBLE_DEVICES='' python -m climb.reading --check` whether or not you reused the original combinations. This checks the frozen development choices and writes a separate `audit/reading-comparison.json`. Never write these combinations to the primary `climb.joint` selection. If all three exceed the limit the report contains no winner.

### Balancing integers and decimals

This is a [follow-up to the decimal comparison](DOWNSTREAM.md#can-mixed-practice-preserve-both-kinds-of-math). It uses the two already verified collections. Within each source file and number of calculations the script pairs the two types, then assigns one problem per pair to each output. It checks every input token, target boundary and per-shard total, including the even split across both mixtures.

```bash
CUDA_VISIBLE_DEVICES='' python -m climb.mixed_practice
CUDA_VISIBLE_DEVICES='' python -m climb.mixed_practice --verify
export PYTORCH_ALLOC_CONF=expandable_segments:True
for tag in a b
do
  name="h-mixed-$tag"
  pools="equations*2,agreed,rephrased_equations,tiny_mixed_${tag}_plain"
  python -m climb.fit --name "$name" --source h-tiny-fresh --lr 0.00005 --method math \
    --pools "$pools" --flat-fit --loss-kernel --save-every 2000 --record-order --route-kernel
  python -m climb.math_eval --source "$name" --suite dev
  python -m climb.math_eval --source "$name" --suite proxy
  python -m climb.paired text h-tiny-fresh "$name"
done
```

Run the online checks for all four fits and both development sets. Use `CUDA_VISIBLE_DEVICES='' python -m climb.mixed_practice --results` to verify common settings and the summed token budgets. Compare each mixture against `h-integer` and `h-decimal` using [the decimal analysis](#extra-arithmetic-with-decimals-and-an-integer-control). The four runs start from the same checkpoint. The two mixtures use every problem in the other two collections once between them.

### Which gains repeated?

Open the seed comparison in the [local report](#paired-comparisons-and-the-offline-report). Choose perplexity reduction or science gain and select a result under either seed to open the underlying pair. The text detail table reports the change in log loss, where lower is better. The summary reports the percentage reduction in perplexity, where higher is better.

`repeat_effects.csv` reconciles the two individual comparisons with each available paired study in `seed_pairs.csv`. Missing studies add no rows. Each row requires two verified 500M pairs with seeds 1337 and 7331 and both unfiltered comparisons for each seed. Average the log loss changes before converting to a single perplexity reduction. The combined intervals condition on these two seeds and resample the same windows or questions for both. They leave out variation across initializations. `figures/repeat.svg` displays each observation separately.

### Are wrong answers just arithmetic errors?

After `climb.arithmetic_ladder`, with the long run on fresh problems also complete, run the following CPU check.

```sh
CUDA_VISIBLE_DEVICES='' python -m climb.trace_checks
```

This is an exploratory breakdown of the saved development responses. We devised it after looking at the run with no pretraining and several of its completions. It has no role in selection or scoring. It uses the two sets of 512 and 1,024 questions and checks the model, prediction and completion file digests. The inputs are the nine short arithmetic runs and H01 after the extended arithmetic lesson on fresh examples. Keep all ten sets of local answers, the verified online evaluation receipts, and the `climb.diagnose` output for each.

We require an entire response in the short calculation format. Each line must have a binary arithmetic expression using addition, subtraction, multiplication or division, an equals sign and a decimal or integer result. We support nested expressions. The final answer must be a single boxed number. A response is **balanced** if every line is exactly equal using rational arithmetic and the last result agrees with the final answer. **Unequal** includes rounding, incorrect equations and division by zero. **Different** means all equalities hold and the box differs from the last result. **Other** covers any syntax outside the check, including prose and incomplete answers. We make no claim that the arithmetic uses the right inputs, connects successive lines or answers the question.

In the local report, `trace_checks.csv` separates these four categories by final answer accuracy. In `trace_changes.csv`, group each pair of answers according to whether they pass this check. The four groups are both models, the candidate alone, the reference alone, and neither model. Within each group, subtract lost correct answers from gained ones. Those differences sum to the change on the complete development set. These groups depend on the model outputs. The table describes where the changes occurred and cannot isolate a causal effect of calculation ability.

### Does changing pretraining mean we should retune the math learning rate?

Use the B01 and G08 models above and the same pools, order, seed and schedule as `b01-practice` and `g08-practice`. Run the two additional lessons in the [rate comparison](DOWNSTREAM.md#does-the-same-fine-tuning-rate-move-two-models-equally-far) before interpreting the displacement measurements.

```sh
PYTORCH_ALLOC_CONF=expandable_segments:True python -m climb.fit --name g08-practice-high --method math \
  --source g08-rates-73m-500m --lr 0.0006 \
  --pools 'equations*2,agreed,rephrased_equations,tiny_plain' \
  --loss-kernel --save-every 2000 --record-order --flat-fit
PYTORCH_ALLOC_CONF=expandable_segments:True python -m climb.fit --name b01-practice-low --method math \
  --source b01-token-73m-500m --lr 0.00006666666666666667 \
  --pools 'equations*2,agreed,rephrased_equations,tiny_plain' \
  --loss-kernel --save-every 2000 --record-order --flat-fit
for spec in g08-rates-73m-500m:g08-practice-high b01-token-73m-500m:b01-practice-low; do
  base=${spec%:*}
  name=${spec#*:}
  python -m climb.math_eval --source "$name" --suite dev
  python -m climb.math_eval --source "$name" --suite proxy
  python -m climb.paired text "$base" "$name"
done
```

Once the tracker has synced, run the following checks. Pair the two rates within each parent, and compare the two parents with either the original or scaled rates.

```sh
export CUDA_VISIBLE_DEVICES=''
for model in g08-practice-high b01-practice-low; do
  python -m climb.verify --online "$model"
  python -m climb.verify_eval --online "$model-math-dev" "$model-math-proxy"
  python -m climb.diagnose "$model"
done
python -m climb.fit_rates
for pair in b01-practice:b01-practice-low g08-practice:g08-practice-high \
            b01-practice-low:g08-practice b01-practice:g08-practice-high b01-practice:g08-practice; do
  a=${pair%:*}
  b=${pair#*:}
  python -m climb.paired mathdev "$a-math-dev" "$b-math-dev"
  python -m climb.paired mathproxy "$a-math-proxy" "$b-math-proxy"
  python -m climb.near_math --compare "$a" "$b" --suite dev
  python -m climb.near_math --compare "$a" "$b" --suite proxy
done
```

The report's `fit_rates.csv` uses FP64 to pool squared entries. It counts 16,416,768 unique input and output weights, 13,189,120 attention weights, 43,253,760 feed-forward weights and 44,051 vector and scalar parameters. For each group, `relative` divides the root mean square change between the two endpoints by the group's original root mean square. We measure the difference between the endpoints. The total path traveled over all updates could be much longer. Text change columns measure increases in nats per token.

### Repeating the selected scratch recipe

The development selection determines a single training path to repeat. After verifying all three families and before running the test suites, generate the plan once.

```bash
CUDA_VISIBLE_DEVICES="" python -m climb.finalists
CUDA_VISIBLE_DEVICES="" python -m climb.repeat_recipe --save
```

Record both SHA-256 values before starting the second initialization. Set `repeat_digest` to the digest printed beside `repeat-recipe.json`. Set `stage` to each target name in the printed plan, in order. Run one stage at a time. Use the original pretraining allocator setting for the 4090 and allow the task stages to expand as needed.

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True
case "$stage" in
  h02-*|j03-*|j04-*) export PYTORCH_ALLOC_CONF=expandable_segments:True,per_process_memory_fraction:0.89 ;;
esac
python -m climb.repeat_recipe --expect "$repeat_digest" --run "$stage"
```

Follow each training job with the ordinary development evaluations and online verification. Compare text loss with the immediate parent and the paired original model. The combined model needs all three development evaluations, the text comparison with the pretraining parent and the online blend verification. The first initialization keeps its original role even if the second scores higher. Keep the recipe and the coefficient fixed.

```bash
CUDA_VISIBLE_DEVICES="" python -m climb.repeat_recipe --check --expect "$repeat_digest"
```

Include `--choices scratch_repeat=s-repeat --math scratch_repeat=s-repeat` alongside the original roles in the selection preview and freeze. Rerun the check against the frozen role assignments. The receipt verifies the two chains, their settings, all training schedules, exposures and online run histories. Policy tasks, if present, share the prompts and generation settings. They may produce different completions.

After the frozen tests, `climb.scoreboard` includes two diagnostic comparisons when the repeat role is present. `climb.report` writes the repeat versus the public checkpoint and the repeat versus the first initialization to `repeat_scores.csv`. Both use the same question filters as the primary results. The intervals for these diagnostics are pointwise 95%. The four wider headline intervals stay fixed. The companion `repeat_stages.csv` lists the matched training stages and their measured costs.

### Starting the 500M cooldown at the phase change

This comparison requires the verified K01 and K02 runs on the same 19-source data. These commands reproduce P01 and its development checks.

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True,per_process_memory_fraction:0.89 python -m climb.pretrain --name p01-cool-73m-500m --recipe extended --group cooldown --cooldown 0.30 --seed 1337 --data-seed 1337 --tokens 500000000 --micro 16 --dynamic-muon --lr 0.0048 --muon-lr 0.0024 --attn-res-blocks 5 --route-kernel --pack-projections
python -m climb.paired text k01-mix-73m-500m p01-cool-73m-500m
python -m climb.choices --source p01-cool-73m-500m --suite dev
python -m climb.paired dev k01-mix-73m-500m-dev p01-cool-73m-500m-dev
export CUDA_VISIBLE_DEVICES=''
python -m climb.verify --online p01-cool-73m-500m
python -m climb.verify_eval --online p01-cool-73m-500m-dev
python -m climb.cooldown_length --first
```

For P02, change `p01-` and `k01-` to `p02-` and `k02-`, set `--seed 7331`, keep `--data-seed 1337` and omit `--first` on the final line. The audit checks both configurations and every label count and learning rate. It pools the two comparisons using identical bootstrap draws across seeds. In `pretraining.csv`, the columns `adamw_sum` and `adamw_phase_two_sum` sum the logged AdamW rates for the entire run and for updates marked as phase two. The latter includes the one update straddling the switch. The same fractions apply to Muon on these runs.
