# Downstream evaluation plan

Written during the first pretraining run, before development or test accuracy measurements. The 500M experiment answers a language-modeling question at a fixed budget. The goal of this separate study is to find out whether training on targeted supervision helps the same small network solve problems. The release already received math and science supervision. Its precise training examples and decoding settings are unknown.

## Comparisons

1. Score the published checkpoint, the document baseline and the matched data variants on the three science development sets without adding weights or training. The scratch models have no chat training at this stage.
2. Apply the same science supervision to A and the strongest scratch contender. Separately compare the published checkpoint with a copy given more supervision. Call these *task-supervised* results. An official split called test remains held out even for a task-supervised model.
3. Compare greedy math answers after assistant-only supervised fitting. Start with identical pools for the scratch comparisons. Compare variants of the same source with and without verified arithmetic stories. Extra examples increase the training budget. If the stories look beneficial, compare against a similar budget from the public pools.
4. Use development results to choose a single candidate per comparison before opening the official test results. A specialist and a combined checkpoint have different claims. Report any regression on the other tasks and on held-out language modeling. Keep unmodified public weights as a common reference.

## What counts as improvement

- Math uses exact normalized answer accuracy on all 1,319 GSM8K test questions, one greedy completion per question. The same parser, prompt, BF16 compute path and limit of 512 generated tokens apply to all models. Missing answers count as wrong. MATH-500 is secondary, with string and numeric normalization only. Report both the measured reference and the upstream reported score, and explain possible differences. Separate results by number of annotated calculations only as a diagnostic.
- The headline science score is the arithmetic mean of raw ARC-Easy accuracy, character-normalized ARC-Challenge accuracy and raw SciQ accuracy. Report the individual components too. Include PIQA, HellaSwag and WinoGrande as transfer checks.
- For every headline comparison, bootstrap paired questions with replacement, preserving the number of items within each task. Report absolute percentage-point differences and 95% intervals. A positive estimate whose interval includes zero is inconclusive. Intervals quantify variation across items and do not include training-seed or model-selection uncertainty.
- Treat a science gain without a math gain as a science result. A model trained starting from the release is a derivative. It cannot establish that a fresh model reached the same result with fewer tokens.

## Development and leakage

Development uses the official science validation sets and 512 questions sampled with seed 8190081 from the GSM8K training split. The released model may have seen that math subset. Neither branch of our supervised math data includes these original questions. The targeted ranking objective sees each continuation independently. It cannot use answer index as an input feature.

Screen pretraining and supervised data with text anchors from protected prompts, plus explicit training/held-out question exclusions. Report short exact overlaps separately. A text filter cannot rule out paraphrases, related textbook passages or exposure in the public checkpoint. We do not add incorrect predictions or test labels back into training.

## Reproducibility

Each run records the parent checkpoint digest, parameters, source receipts, optimizer choices and the number of processed positions and labels. The journal and checkpoints stay local. W&B receives numerical telemetry and configuration. The release comparison and the scientific claims should be reproducible from the saved command lines and the evaluation harness in this branch.
