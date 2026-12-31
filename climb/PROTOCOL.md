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

## Architecture extensions

Added while A was still running, before B or C. Two planned comparisons use the best matched data mix. Use the same seed and positions as the chosen control and count all trainable weights.

* Enable the repository's five-block attention residual option with `--attn-res-blocks 5`. Test whether it provides a lower development mean at an acceptable throughput cost.
* Trade feed-forward width for two adjacent-token lookup tables with `--bigram`. Starting from width 1,408, remove 64 channels from each of the three matrices in each of 20 layers. This frees 20 × 3 × 512 × 64 = 1,966,080 weights. Two 60,928 × 16 tables and one 32 × 512 projection use exactly that budget. There is no projection bias. The resulting model has 72,903,699 parameters. An input projection initialized to zero lets the new pathway learn gradually. Each lookup sees the current and previous token only, and is masked at the first token, document boundaries and left-padding boundaries. A static decode cache carries the last token across generation steps.

The bigram test is motivated by [Engram](https://arxiv.org/abs/2601.07372) and the [modded-nanoGPT bigram experiment](https://github.com/KellerJordan/modded-nanogpt/blob/master/records/track_1_short/2026-01-19_BigramHashEmbedding/README.md). This smaller model uses a simple input lookup. It does not implement the full conditional-memory architecture. Equal parameter counts do not imply equal arithmetic cost. Report actual throughput and wall time.

Training configurations that change learning rates or cooldown fractions are exploratory. Keep them separate from the data-only result.

## Follow-up on document order

At 393,216,000 positions A had a slightly higher mean validation loss than at 327,680,000. The switch at 350M moved a large amount of probability onto synthetic code. This motivates two separate checks.

1. Evaluate the frozen 327.68M checkpoint on unseen samples on each side of the switch. This measures the difficulty of the next data at fixed weights.
2. Uniformly permute the documents of A after packing and train another 500M model at the original settings. Check equality of the sorted multiset of document digests, retaining the truncations, multiplicities, EOS tokens and label count. This comparison includes changes in chunk boundaries, nearby documents and gradient order. It is exploratory, separate from the original A/B/C selection.

For a controlled follow-up, keep the model seed and data seed fixed at 1337. Compare original and permuted streams on the final four-domain mean, the individual losses, and the development science score. A different development trajectory by itself is insufficient evidence of a final benefit.

### C contamination amendment

Before training C, a secondary full-token scan found four questions from our GSM8K training-split holdout in a single FineMath 4+ document. The original anchor guard covers official tests and text-development documents. The GSM8K development split was selected later. To preserve the validity of that comparison, remove the entire 32,616-position document. Replace it in place with a sufficiently long unused FineMath 4+ document, truncated to the exact same count. Preserve all other examples and every EOS position. The parent and corrected digests are frozen separately. No question labels or test performance informed the replacement. Also report a secondary development comparison excluding those four items from all models.

## Optimizer screen

After the matched comparisons, screen the peak rates on a 125M-position development pilot with 954 updates, 100 warmup steps and a 20% cooldown. Keep batch, seed, input stream and architecture fixed within the screen. Start with a two-by-two comparison using AdamW rates of 0.0006 and 0.0012 and Muon rates of 0.0006 and 0.0024. The low-low cell is a matched short-budget control. If a best result is still improving at a boundary, a further pilot may test that direction. Check gradients and all four development losses.

Use final mean validation loss for this screen, then retest a selected setting at the full 500M budget. A shorter run changes the number of updates, the timing of the second phase and the relative length of warmup. A short pilot alone cannot establish that the full run will improve. Treat screening as exploratory and distinguish architecture, training-rate and data changes from one another.

## Additional seed for two close data recipes

Added after the first 393,216,000 positions of C. The development means of B and C were 0.0023 nats apart, with opposing effects on general text and math. Run a second initialization of A, B and C, using seed 7331 for the model and retaining the exact original input streams at data seed 1337. Use the 16 × 4 configuration with dynamic Muon replay throughout the second set. This removes the mid-run change of microbatch from the second A comparison.

The architecture comparisons at seed 1337 use the data recipe with the lowest final 500M development mean at that seed. Use the two-seed average of the final 500M means to choose a recipe for the subsequent short optimizer screen. Keep the original requirement of 0.02 nats and improvement in at least three domains for a meaningful data claim. Ranking two near-tied means to choose a control does not make the gap meaningful.

Report both final seeds and paired text intervals separately. A pair of model initializations is too small a sample to estimate the distribution across runs. The shuffled-baseline and architectural experiments are separate exploratory results.

## Inference checks on the new paths

Before the first held-out point in D, we added two ways to probe what this model uses after training. First set each learned residual query to zero, which makes its source weights uniform. Also replace each routing distribution with its own mean, estimated on eight fixed 2,048-token windows from the training file. The latter keeps the layer's average preferences for particular input blocks and removes variation across tokens. The estimate uses the original network throughout calibration. Distributions can change once earlier layers have been altered.

For E, temporarily set the bigram projection to zero. Re-score the same held-out texts, using identical labels and paired intervals. In both experiments all changes occur in memory on copies of the weights. A large loss increase would show reliance on a pathway that the rest of the network adapted to. It cannot establish that the pathway helps when we train from scratch. B versus D and B versus E are the training comparisons.

### Where the adjacent-token input may help

Before training E, count how often each pair of consecutive input tokens was eligible to influence the training objective. Split held-out predictions by that training count, using buckets for zero occurrences, 1–9, 10–99, 100–999, and at least 1,000. Keep a separate bucket for positions with no preceding token in the document or context. Do not count a current input of EOS, since it has no prediction loss and later predictions cannot attend to it. A prediction whose target is EOS is still eligible. All groups are defined using information available before the target.

Compare E against B for each domain and group using the same loss arrays as the overlap sensitivity check. Use paired resampling of contiguous 8,192-position blocks with per-draw label weighting. These are exploratory subgroups. The architectures differ in both feed-forward width and the input feature, so an association with exposure alone cannot identify a causal mechanism.

#### Amendment before starting E

The first implementation at `089281c` sent the 16,544,614 distinct eligible pairs in B to just 15,953,854 distinct pairs of rows. We changed the first index before training E. With the new two linear indices modulo 60,928 the determinant is coprime to the row count. Each vocabulary pair has a distinct pair of indices. Individual rows are still shared. The median row sees 271 distinct pairs in each table. This preserves the model size and the number of table reads per token.

We verified both versions against the entire training file using `python -m climb.pair_usage`. Of the 500,000,000 input positions, 498,967,593 have a usable preceding token, 638,079 are first in their context or document and 394,328 are ignored. The development groups matched byte for byte after the change. The new version uses every row in both tables. It gives 16,544,614 distinct joint addresses. This check says nothing about whether those features will be useful.

### Execution choices after the D comparison

B and D used the same seed, token file and effective batch. We checked the initialization independently. All 301 common parameter tensors in the two models matched before training. D evaluated the original residual implementation throughout. The same seed in E leads to different initial weights because the changed feed-forward dimensions consume a different number of random draws.

Keep the original projection implementation throughout the E and shuffled runs and the second set of three data comparisons. Use one combined QKV projection and a combined pair of feed-forward projections for every cell of the short optimizer screen. The optimizer retains its individual parameter tensors. A 24-update replay from A found 5.62% higher throughput for this choice. Return to the original projection implementation for the 500M ordinary-residual confirmation so the corresponding data control shares its execution path.

The separate five-block implementation uses a fused residual reduction. Its first replay was 33% faster than the upstream D implementation with the same microbatch. It had small, nonzero numerical differences. Treat any combined architecture and learning-rate experiment using the faster path as exploratory. When comparing with the release, keep these exploratory runs distinct from all frozen-budget comparisons.

### Quantifying the context change after shuffling

Added during F, after the first 65.536M result. Permuting entire document fragments preserves the target and the preceding input at every supervised position. It can still change which earlier words are visible because the boundary of a 2,048-token row moves relative to the document. Match each label by original fragment number and offset. Compare the available prefix length in one global layer and one local layer. This describes the input files and is independent of any model score. Sampling and gradient order also change. The final A versus F result cannot isolate a pure curriculum effect.

## Repeated passages within one training stream

After the first six pilots, before starting the longer pretraining run, measure a different form of repetition from whole-document deduplication. Use the original, token-quota, cleaned curated and extended files separately. Sample 131,072 distinct starting offsets uniformly without replacement from all contiguous windows of 64 tokens wholly inside a document, excluding end markers. Repeat the calculation for 16 and 256 tokens. Eligible starts differ across widths.

Find the first exact occurrence of every sampled sequence in that same file, comparing all token IDs. Count how often an earlier document contains the same sequence. Show whether that first copy is in the same source. Report repeats within the sampled document separately. Count by eligible starting position, so two adjacent overlapping windows are separate possible observations. Intervals measure sampling error in estimating a proportion for a fixed file. They do not cover variation across datasets or training runs.

Use this as a check on the data behind the longer budget and as guidance for a possible 10B-token recipe. Code, boilerplate and repeated instructions can yield matches without indicating a duplicate document. Keep the comparison with evaluation sets separate.

## Do different initializations change the same answers?

The first two A-to-B science development changes rounded to the same +1.27 points. The individual paired intervals included zero. As an exploratory follow-up, check whether the same questions changed from wrong to right or from right to wrong under both initializations. Include all three pairs of data recipes. Keep selection unchanged.

For an interval on the mean change across these two trained pairs, resample questions within each science domain and 8,192-position blocks within each text domain. Keep the four observations on an item together. Do not count a question twice because two models answered it. For each bootstrap sample average the two changes on those same items. Report the ordinary mean over tasks and the source-level counts. These intervals condition on the two available initializations. They do not estimate uncertainty over the choice of initialization.

## Comparing the four rate settings

Before the first short pilot, fix the order of the first four trials as low–low, high–low, low–high and high–high, with AdamW first. For each of the two rates, average the two final loss changes from low to high at fixed settings of the other rate. Estimate the interaction by subtracting the AdamW effect at low Muon from its effect at high Muon. Show the direct high–high versus low–low change separately. Negative changes indicate lower cross-entropy. The interaction measures departure from additivity.

Resample the same text blocks for all four models and weight by the count of valid labels in each domain. Report how many global gradient norms exceeded 1.0 before clipping. Separate the last 454 steps from the first 500, since early training can exceed the threshold even at the original rate. Keep any later boundary probes outside the factorial contrasts. Select the lowest final mean among completed rate settings for the 500M follow-up and disclose any incomplete trials.

## Longer training on the extended data

The 2.5B experiment is a separate fresh initialization. It uses the 19-source extended stream, 70% / 30% mixture schedule, 131,072 positions per update, seed 1337, warmup over 100 updates and cooldown over the last 10%. Use the 500M confirmations to choose rates and residuals. Prefer the original setting unless the other setting lowers mean loss by at least 0.02 nats and helps three domains. Consider elapsed time and any instability as well. The extended stream changes many data sources at once and consumes more tokens. Comparing it to a shorter run does not isolate a pure scaling effect.

Save the state at steps 4,000, 8,000, 13,000 and 17,000 in addition to the final checkpoint. They correspond to 524,288,000, 1,048,576,000, 1,703,936,000 and 2,228,224,000 positions. The third is the last 1,000-step validation before the change of data. The fourth is the last before cooldown. Apply the same science development evaluator to all five checkpoints. Report changes on paired validation questions, keeping the same answer metrics. Only the final checkpoint is eligible for subsequent fitting and the frozen comparison.

Use all examples for primary scoring. For the short exact-match exclusion and the secondary text overlap analysis, add the extended file to the list of scanned streams. The released model's exposure history is unknown.

### Exploring the boundary of the short screen

At 125M positions the high–high cell won. The first additional point doubled AdamW again at fixed Muon, to 0.0024 each. That pilot has improved mean loss by 0.0251 relative to the high–high cell at 98.304M positions. If that advantage lasts to the final check, try AdamW 0.0048 at the same Muon rate. Then hold the best completed AdamW setting fixed and test Muon 0.0096. If it loses, also try the intervening 0.0048 rate. Stop at these bounds for this screen. Use all completed pilots and disclose failed or incomplete runs.

These additional points are an adaptive search. Keep them out of the original four comparisons, and use a fresh training run with the selected setting at 500M. If the 500M confirmation fails the original criterion, additional screen results cannot substitute for it.

## Checking the chosen rates at 500M

With the rates selected and G08 underway, before the first full-budget validation, compare two ordinary and two block-residual models that read the identical B file. Compare each residual setting at the original and selected peak rates. Report the difference in changes in validation loss and science accuracy to see whether the two gains add on this workload.

For the interaction, subtract the ordinary model's change from the five-block model's change when both peak rates change together. Use the same windows and questions in all four terms of a paired bootstrap. Show time taken, warmup and clipping counts as well. Treat this contrast as exploratory. The earlier D run used smaller microbatches and the original reduction. G09 uses a specialized reduction and combined input projections. The effect can include numerical and implementation changes. The models share one seed. This analysis adds detail to the previously fixed decision rule for the longer run.

## Two batches with unusually large gradients

During G08, after it passed step 600, the existing four runs over the B file showed a surprising pattern. Across updates 501 onward the two largest gradient norms occurred at steps 821 and 1,206 in B01 and its second seed, D01 and E01. Select these two batches for an exploratory inspection. Before G08 reaches them, record both positions. Report their actual pre-clipping norms and ranks among updates after 500 for each of the four earlier models, G08 and G09.

Check what the two batches contain using source counts, document boundaries and token repetition. Compare them with the remaining batches. A batch that includes a long repeating pattern can contribute many nearly identical token gradients. This is a hypothesis. Neither a high repetition count nor a high gradient norm by itself proves that a particular document caused a spike. Leave all training data and gradient clipping unchanged.

### Holding the weights fixed

At step 750 in G08 we saved a copy of the existing checkpoint (SHA-256 `e3019db7c6c60643c628ecffa2111a6038cac851fa6043c9656a6e6f0c8b5694`). Step 821 was then the largest gradient since step 500, with a norm of 3.80. In G09 also retain snapshots just before these batches at steps 820 and 1,205.

For a diagnostic only, replay each original batch in three ways. Keep all input tokens, sequence boundaries and attention masks fixed. Backpropagate through (i) all valid targets, (ii) just those in the single document occupying the largest share of input positions, (iii) all other valid targets. Use the original count of valid labels as denominator in all three. Compare the vector sum to the complete gradient, and report norms as well as the remaining loss and gradient if averaged over the other targets alone. This is a local attribution on fixed weights. It cannot tell us whether removing a document before training would improve final scores.

Use the G08 step-750 checkpoint on both batches and on steps 726, 995 and 1,542 as descriptive controls. We picked these controls after inspecting the original runs. They include a dense run of tabs, a long math document and a frequent short period respectively. The G09 snapshots allow separate checks starting from the actual pre-update weights for steps 821 and 1,206. This analysis does not change any optimization step or candidate selection.

## Distributing long documents across updates

After the two flagged gradient spikes persisted through step 1,206 of G08, plan one additional 500M run, I01. Start from scratch with the G08 architecture, initialization, exact token file, rates, batch size and ordinary implementation. Change which rows the optimizer sees together during the constant-rate portion of the run. Keep this experiment separate from the choice of the longer training recipe.

Arrange 64 consecutive updates as 64 rows by 64 sequences. Take the transpose. Each new batch now has one sequence from each original update. Move each sequence with all of its original next-token labels, including the one after the last input token. No row acquires new context. Repeat independently for every complete square within a single phase and the stable part of the schedule. Leave the warmup, the phase-crossing update, any remainders and cooldown untouched. This changes 3,264 updates in 51 groups. No token moves across a phase boundary or to a different learning rate.

Verify the original and permuted inputs, per-row label masks, lookahead targets, counts and order digest. Compare the first 100 updates before the order changes. The local test concerns the two 64-update groups containing steps 821 and 1,206. Report the maximum norm and number of updates requiring clipping in each group, plus the median, 99th percentile, maximum and clipping count for all changed groups. Also report mean validation loss with its paired interval, domain losses, science development accuracy and elapsed time. The hypothesis is that spreading a long document over many batches reduces the size of the largest gradient. Whether this improves the final model is a separate question. A change in the sequence of optimizer states or the per-label weighting within each batch can matter too.

## Learning from 500M familiar or fresh positions

Begin both J runs from the same completed 2.5B H01 checkpoint. Restart the optimizers so the treatment does not depend on retaining their state. Warm up over 100 steps to one quarter of H01's peak rates for both optimizers. Reduce them to a tenth of the new peak over the last 40% of updates. Keep H01's architecture, batch shape and execution settings. A continuation counts as 3B input positions over its lifetime, with 500M additional positions in one branch.

Take 14 sources from the extended pools. In J01, each document must be an entire document that H01 read. In J02, each must be absent from H01 by both normalized document identity and exact tokens, with the same source and length as its partner in J01. Exclude documents truncated to fill H01's quotas from the repeated pool. Select without replacement and without cutting any document. Hold the positions of all end markers, the number of targets, source sequence, learning-rate schedule and seed fixed. Keep the same source weights throughout the continuation. Verify all matched pairs, the source totals, and the full and short prompt scans independently. Earlier pilots do not contribute weights to H01. Freshness here is relative to H01. Related content and common passages can still appear.

Use the original four-domain mean loss as the primary comparison between J02 and J01. Also compare each to the shared parent and report science development scores and training time. Use paired intervals and a secondary text score omitting exact passages from the union of streams. Measure the fraction of 64-token windows with exact copies in H01. This experiment conditions on one trained parent. It does not measure the effect of longer training at an unchanged mixture or the value of repeats outside this matching scheme.

H01 remains the common parent for the initial post-training comparisons. Consider the stronger continuation for an extra round of task training if its mean loss improves on H01 by at least 0.01, at least three domains improve, and the science development mean is within one point of H01 or better. If both qualify, prefer lower text loss. Repeat the selected science recipe and the more successful arithmetic practice strategy to assess transfer. Use the same development sets and joint selection rule. Exclude the official tests from all of these decisions.

### How stable are science answers through the long run?

Before starting H01, add a descriptive analysis of the five previously selected checkpoints. A flat average can reflect the same answers or different answers that cancel out. For each science development problem, record only whether its answer was correct under the headline rule for its task at each saved point. Distinguish five disjoint patterns. An answer can be correct every time, incorrect every time, switch to correct just once, switch to incorrect just once or change correctness at least twice. The last category can mean either a recovery or a reversal. No information about the states between observations is available.

For adjacent checkpoints, report the number of wrong-to-right and right-to-wrong transitions, each task's accuracy and the equal-weight science change with its paired interval. Also compare H01 to both continuations, and the two continuations to each other. Preserve each development question's identity. The descriptive transition counts use actual item totals. The science mean continues to weight the three tasks equally. Both continuations are branches from the same parent. Keep them out of the five-point histories.

Use only the previously declared 0.01 text threshold, the count of improved domains and the one-point science tolerance to decide whether to post-train an additional continuation. A later reversal on an individual question is not a reason to select a different checkpoint or change the labels.

## Matching the extended recipe at 500M

While H01 was below its first validation step, add a fresh 500M control, K01. G09 and H01 differ in both data and training length. Train K01 with G09's learning rates, routed architecture, schedule, seed, batch size, implementation and number of updates. Use the H01 pools and the same 70/30 phase split. Require every source's position count in each phase to equal exactly one fifth of H01's. Repack in isolation and verify the byte digest. Repeat the prompt and passage scans on the actual short file.

Compare G09 with K01 to measure the change of data recipe at 500M. This includes the particular documents and order. Compare K01 with H01 at their endpoints to describe the effect of the larger budget at matching source weights. The end of warmup, the change of data and the cooldown occur at different fractions or numbers of positions. This is a single-seed comparison of two training budgets. It cannot estimate a general scaling exponent.

Use the final four-domain mean and all four domain-specific losses with the original paired comparisons. For a meaningful recipe improvement retain the 0.02 threshold and require improvement in at least three domains. Report science development performance and exact-passage sensitivity separately. Exclude K01 from the choice of continuation, post-training parent and official-test contenders.

### How much is the first long-run checkpoint missing from cooldown?

At step 4,000 H01 will have seen 524,288,000 positions with its optimizer at the peak rate. A completed 500M trial has already reduced its rate by a factor of ten. To measure this difference, keep a separate frozen copy at step 3,500 with full optimizer state. Use the replay code to run the same next 500 updates twice, preserving the training configuration, batches and source order.

For the control, use the original 19,074-step schedule and compare its final validation loss to the original H01 measurement at step 4,000. In the second replay, set the end of the schedule to step 4,000. Rates must match for the first 100 updates and fall only in the last 400. Verify all inputs, rates and scores and report the paired change on the same four text domains. Report any discrepancy between the live and replayed control. These are disposable diagnostics at a shared prefix. They do not replace the 500M comparison with K01, train on the second data phase or supply any weights to test candidates.

### Can batch contents predict future gradient clipping?

The original ordering experiment found two large spikes associated with documents that filled more than half an update. A third clipped update in G08 had 22,232 occurrences of a single token. During H01 through step 3,576 we have seen three post-warmup norms above one since step 500. Before looking at any H01 gradients after step 5,000, make a prediction from the packed inputs alone.

Use every full update from 5,001 through 19,073 inclusive. Mark an update if either of the following holds.

- A single contiguous document fragment occupies at least half of its 131,072 input positions. Include a document’s end marker when present in the update. A document that straddles two updates contributes only the fragment inside each one.
- A single nonboundary token ID accounts for at least one tenth of the nonboundary input positions.

Freeze a digest of the predicted updates before the first scored step. Use a pre-clipping norm strictly above 1 as the outcome. Count hits, misses and false alarms. Report the share of flagged updates that clipped, the fraction of all clips captured and the clipping frequency on unflagged updates. Also describe the two component conditions individually, including overlaps. A useful warning should have higher risk among the flagged updates, while capturing a meaningful share of clips with few false alarms. Report the raw counts even if there is no association. The gradients are sequentially dependent. This is a prospective diagnostic on one training trajectory. Leave the data, batching, optimizer and clipping unchanged.

### Restarting immediately before the two spikes

Before the first I01 validation we checked the first 100 updates. The configuration, data and supervised counts matched G08 before the row transposition began. The initial loss and norm agreed, but the norm differed in the fourth decimal place by update two. The largest loss difference in those first 100 updates was 0.06262 or less. Thus even before the order changed, the numerical trajectories were not identical. We cannot attribute every subsequent numerical difference to row order.

Add two local comparisons starting from saved G09 checkpoints after steps 820 and 1,205. Restore the same model, optimizers and random states before each replay. Compare the original next 64 updates to their transpose, with the same supervised predictions, inputs and learning rates. For a numerical control, also run a second copy in the original order. Use the original G09 run as an additional check for the unmodified batches. These two windows start at the extreme batches. They are deliberately shifted relative to the windows in the complete I01 experiment. G09 also uses residual mixing, while G08 and I01 use ordinary residuals.

For each window, compare the largest pre-clipping norm, count above one, first-step loss and norm, and the final text loss across the four development domains. Report how far the two controls drifted from each other. Recompute and compare all 4,096 rows and their lookahead labels in each ordering before scoring. Both interventions are local to selected extremes. Neither the validation scores nor the number of large gradients in these short replays can establish a general benefit. Discard the replayed weights.

### Does the batching improvement transfer to the stronger 500M architecture?

At 131M positions I01 had a 0.049-nat advantage over G08, and peak norms in both preselected groups fell below clipping. Before seeing its final loss, set a criterion for trying the combination. If the final mean improves by at least 0.01 nats over G08 and at least three domains improve, run one more 500M pilot, L01. This is a screening threshold. The original 0.02 threshold for describing a meaningful data gain still applies.

Start L01 from scratch with G09's five residual blocks, combined projections, execution path, optimizer settings, data and seed. Use exactly the sequence permutation of I01, including its unchanged warmup and cooldown. Compare L01 to G09 for the order effect and to I01 for the architecture and implementation effect. Report mean validation loss, all domains, paired intervals, science development and throughput. Check the configuration, order fingerprint, stream and supervised target counts.

This is an adaptive follow-up to an encouraging intermediate result in a single seed. It will not change the already selected longer training recipe, downstream selection rule or official test slate.

For an exploratory comparison, subtract the order effect on G08 from the order effect on G09. This is (L01 − G09) − (I01 − G08). Use the same sampled windows and questions for all four models on each of 10,000 bootstrap draws. A positive interaction on text loss means that spreading the sequences helped less on the five-block architecture. Compare clipping on the same 3,264 changed updates separately from the full run. As with the comparison of learning rates, the intervals only describe variation across evaluation items. This follow-up was planned after I01 finished and before starting L01.

## Would the other initialization benefit too?

The 500M comparison of document sampling and token quotas already used seeds 1337 and 7331. The rest of the progression to the 19-source mix was run at seed 1337. Its 18.8% drop in geometric mean perplexity and 3.59 point science development gain over A01 motivated a replication. Make no additional choices of learning rates, residuals or mixture based on the second initialization.

If compute remains after the downstream experiments, use seed 7331 for the 500M endpoint (K02), the tuned ordinary model (G11) and the tuned five-block quota model (G12). Retain data seed 1337. The endpoint is the first priority in case of interruption. Use the existing A02 and B02 as controls. Keep the original training configuration and numerical path of each tuned model, including its 16 × 4 batch. Use the current expandable allocator with its 0.89 memory limit. The original runs varied in allocator settings. In particular A used different execution settings before resuming its first run.

Compare A to the endpoint and B to the tuned ordinary model. With all three replicates available, also compare the tuned ordinary model to the tuned five-block model and the latter to the endpoint. Report the individual effects at each seed and their paired two-seed average, resampling questions or text windows once per draw for both seeds. Compare each domain and the science development mean. Keep the evaluation intervals conditional on the two trained pairs. Neither two seeds nor thousands of evaluation questions characterize the distribution over training runs. Do not include the second initialization in selection, additional training or official evaluation.

### Combining sequence order with the 19-source mix

Through 131,072,000 tokens the interleaved L01 model has a 0.05597-nat advantage over G09. At 500M, if this advantage is at least 0.02 and remains positive on at least three domains, check whether it transfers to our strongest short mixture. If time permits after the planned comparisons, train M01 using K01's settings, seed, two-phase stream and allocator, adding only the sequence permutation used by I01 and L01. Compare M01 with K01 on identical evaluation windows and science development items. Compare M01 with A01 separately for the overall change from the baseline. Report clipping and loop time along with the losses. This conditional single-seed check is excluded from all post-training and test decisions.

## Should we spend the same parameters on more key and value heads?

The cache measurements used two key and value heads for eight query heads. At fixed parameter count, could giving each query head its own keys and values improve training enough to warrant the larger cache?

Use K01 and its planned replication K02 as controls. In a new model, N01, take the same 500M positions and every training setting from K01. Increase the key and value heads from two to eight while keeping the query heads at eight. Reduce the feed-forward width from 1,408 to 1,152. Each layer gains 2 × 512 × 6 × 64 weights in the key and value projections and loses 3 × 512 × 256 in the feed-forward projections. These are both 393,216. Across twenty layers the model still has 72,945,683 parameters. The two changes must be interpreted together.

Use the same data order, peak optimizer rates, routing, initialization seed and 16 × 4 batch where feasible. Changing the shapes changes the random draws for later tensors. Keep the same 131,072 positions per update even if memory pressure requires a smaller microbatch. If time permits after the planned replications, repeat as N02 with seed 7331, regardless of the first result.

Compare paired four-domain losses, paired science development results, training time, live memory, clipping and cache size. A fully allocated BF16 cache stores two 64-wide tensors per layer and key/value head for each token in each sequence. For each completed pair, also measure BF16 decoding with the ordinary static PyTorch cache. Time alternating rounds with the same forced tokens at 16 and 128 sequences of capacity 512, plus 128 at capacity 2,048 if it fits. Report live cache bytes and elapsed decode time separately. Exclude model loading, prefill and graph capture. Keep the group-of-four FP8 kernel out of this comparison, since it only works for one of these models. The new models have no role in selecting finalists or scoring official tests. A smaller text loss cannot establish an improvement on downstream tasks.

## When should the learning rate start falling?

The replay at H01 step 4,000 compared a flat rate with a finished schedule on the same 500 updates. Our 500M experiments already spend their last 10% of updates cooling down. They begin reading their final data mixture at 70% of the way through training. Can a schedule that starts its decline at this transition improve on a completed 500M run?

After the main experiments, compare K01 and K02 with new runs P01 and P02. Keep the exact same 19-source stream, data order, 500M positions, architecture, 16 × 4 batch, execution path and pair of seeds. Start fresh and change the cooldown fraction from 0.10 to 0.30. Use the same 100-step warmup, peaks, square-root rule and final tenth of the peak rate. This makes the rate fall on the final 1,144 updates instead of 381. The mixed update that crosses 350M positions still has the peak rate. The first lower rate is on update 2,672 instead of 3,435. This contrast changes both the time spent at each rate and the total of the rates across updates.

Run both initializations if compute permits, independent of the first result. Verify source and target counts, configurations and the rates of both optimizers at every update. Measure paired four-domain losses and science development, elapsed training time, clipping, and the fraction of the original sum of learning rates in phase two. Report each seed and the paired average, resampling evaluation items together across seeds. Keep the 0.02-nat and three-domain threshold for describing a meaningful improvement. Show any reversal from the first seed to the second. These new runs have no role in model selection or the official evaluation.
