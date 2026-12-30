# 500M pilot comparison

Written while A was in progress, before the first development point. This is an independent small-budget study. The public model has a much larger budget and post-training.

## Question

How much does controlling the unit of sampling change validation loss and early capability at fixed compute? We suspect that the number of tokens per document makes the nominal mixture a poor guide to what the model actually reads. A second question is whether a more educational and arithmetic-heavy recipe helps.

## Matched arms

Train from a fresh initialization, seed 1337, on the same single RTX 4090. Use 500,000,000 input tokens per arm. The first 350M and last 150M use separate mixture schedules. The model, batch size, learning rates, optimizer and evaluation remain fixed for A through C. Save actual counts, SHA-256 digests and per-step loss. Use identical data seeds in these arms. Compare loss against tokens consumed and separately compare elapsed time.

| Arm | Data | Purpose |
|---|---|---|
| A | Original document weights applied to bounded pools | Scaled baseline |
| B | The same weights treated as token quotas | Isolate sampling unit |
| C | Fixed quotas for seven sources | Evaluate an alternative recipe as a bundle |

For B, consume FineWeb-Edu in the original shuffled order and then draw from the second pinned shard to reach 220M. Rounding occurs on phase boundaries and the last document for each source may be truncated. The larger share of relatively short documents also changes the number of ignored beginning-of-document targets. Report that quantity.

C has 36% deduplicated FineWeb-Edu, 25% FineMath 4+, 15% Cosmopedia v2 textbook formats, 10% Stack v2 Edu, 7% Dolmino Wiki, 5% deterministic exercises and 2% short augmented OpenMathInstruct-2 worked examples with the last boxed answer matching the dataset label. C changes many things at once. Do not attribute its result to a single dataset.

## Selection and evaluation

* Primary pilot metric is the unweighted mean of the four domain losses at the exact final step. Within each domain, weight by valid next-token labels. Smaller is better. Report all four domain losses and the final-step delta. The best intermediate checkpoint is not a substitute for a final checkpoint.
* For a meaningful effect, require a gain of at least 0.02 nats in the mean, with at least three domains improving. Repeat the strongest data contrast with a fresh initialization if practical. Report per-seed results even if inconsistent. A bootstrap over validation windows measures uncertainty from the sample of text only.
* Try the repository's block attention residual option on the best data arm. Count all trainable parameters, including the shared embedding only once, and report speed as well as quality. Keep models below 100M total parameters. Exploratory optimization changes will be recorded separately.
* Use ARC-Easy, ARC-Challenge and SciQ validation for development. Reserve their official tests, HellaSwag validation, WinoGrande validation and GSM8K test for a frozen comparison. Use a shared evaluator on the published checkpoint and our models. For language-model scoring, report raw answer log likelihood accuracy and character-normalized accuracy wherever appropriate. Predeclare ARC-Easy raw, ARC-Challenge normalized and SciQ raw as the three headline science metrics. Their unweighted mean is the science score. Use paired example resampling for differences.
* Compare math generation only for models trained to follow the chat format. Primary math measure is one greedy answer per official GSM8K test question. Keep the prompt, parser and budget fixed between models. Report invalid answers and the sample count. The published pass@1 number lacks a full decoding specification. Compare to our own rerun of the same weights.
* Keep post-training, if used, separate from the 500M comparison. Distinguish weights trained from scratch from any experiments adapting the public checkpoint. Measure retained language-model ability alongside the target task. A narrow win does not establish a general ranking.

## Reproducibility limits

The upstream corpus order, full data lineage, model seed history and checkpoint exposure to the holdouts are unknown. Files are pinned, some are bounded prefixes, and the overlap filter is approximate. The development score gives equal weight to four chosen domains. It is not a reasoning benchmark. One GPU and a few seeds do not establish a scaling law.
