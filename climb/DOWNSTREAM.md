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

## Additional development check

The public checkpoint answered 157 of the 512 held-out GSM8K training questions correctly in our setup. Its original training used GSM8K. To reduce dependence on this particular split during selection, also score a second, fixed set of 1,024 short-answer problems drawn from the unused suffix of OpenMathInstruct-2 shard 8. The first 122,688 rows were processed for our pretraining pool. Choose from later rows labeled augmented_gsm8k, restrict to numeric answers that match the recorded boxed result, and exclude questions that become identical after stripping punctuation and replacing numbers. The exclusions cover the original GSM8K questions, the entire supervised shard and the full pretraining prefix. Prior exposure by the release is still possible. This set has a different generator and difficulty distribution from GSM8K.

Use these two development sets to check consistency. Favor a math candidate that improves on both. When they disagree, prefer an improvement on the new development set and report the disagreement. The official test remains the primary math assessment. Use separate greedy calls with the same prompt and completion limits as before.

## Retention after targeted training

A first pass over the science examples raised development accuracy on A and on a copy of the public checkpoint. At the same time, it increased their four-domain language losses by 0.282 and 0.129 nats. This motivates an exploratory comparison on identical examples, updates and rates. Add twice the forward KL from the frozen parent on 256 randomly selected predictions per step. Draw four 512-token contexts from B's training stream for each update. Account for those extra positions separately. Each step evaluates the frozen parent as well as the trainable model. Repeating B examples adds compute even for a model that already read that stream.

For a general-purpose candidate, prefer smaller text degradation while keeping the science and math development gains. For a specialist, prioritize the named task. Check the effects of combining changes or shrinking the weight updates using the same development measurements. Do not use held-out test results to choose a coefficient, regularization strength or model.

## Learning from the model's own answers

Before drawing any candidates, fix this exploratory comparison on copies of the released model. Draw four completions for each of 4,096 distinct prompts from the audited GSM8K training and answer-agreement pools. Use seed 1337, temperature 0.7 and a limit of 320 tokens. Keep only groups with a finished correct answer that passes our simple equation checks and a finished incorrect answer. Both must satisfy the format check. Match lengths within each group. This is one frozen batch of samples from the parent. It is possible for a correct answer to have an incorrect rationale.

Train two copies at a peak rate of 0.000005 with the same selected prompt groups and update order. One maximizes the probability of the successful completions. The second also compares successes to mistakes, using a logistic preference loss relative to the parent with beta 0.1 and a positive next-token loss weight of 0.4. Count the positions separately, since the preference method evaluates both answers for both the learner and the reference. Keep test-time decoding greedy.

Reconstruct the selected pairs from all saved draws and independently check each training and W&B cursor. Use both development math sets and four-domain text retention for selection. A higher sampling success rate or an increase in the preference margin during training cannot demonstrate a test gain.

## Where a SciQ development gain comes from

Added after the first science fits and before inspecting the overlap breakdown. SciQ includes a supporting passage, unlike the other headline tasks. On validation only, count which endings appear verbatim in the passage after Unicode normalization, case folding and splitting on punctuation. As a diagnostic, choose uniformly among the matching options, or uniformly among all four if there is no match. Report the expectation of that rule. It uses neither labels nor the question when deciding which answers match.

For the unmodified and supervised models, split accuracy by whether there is exactly one literal match, no match or more than one. Also rerun the same validation examples after removing the passage or replacing it with a different validation passage, keeping the question and candidate endings fixed. Leave originally empty passages alone. Use one fixed permutation and the ordinary raw SciQ metric, with question-paired intervals. Inspect the gain from supervision in each setting. A changed prompt can itself affect performance. A difference does not measure a model's store of scientific facts. Keep these checks separate from the original science score.

## Matching the cost of the extra stories

Before the first B math comparison, reserve a third arm in addition to the original training examples and the original examples plus hosted stories. Append examples from the public math pools instead of the stories. Take whole records from the prepared GSM8K training set, its checked short version, the rephrased training questions and the OpenMath agreement pool. Use the same unmodified assistant masks. Match each added sequence's total token length and match the total count of assistant labels over all additions. Use each public record once before repeating it within a length group. Choose records using training lengths only. No generation or model score is used for this selection.

The added records keep their index within the pool. Verify that the two expanded fits use the same batching order, padded shapes, positions, step count and learning rates. Counts of supervised tokens within an individual update may differ. Some public prompts are repeated from the initial pool or shared by alternative explanations. The comparison is between two ways to spend an extra token budget. It cannot isolate the value of a particular generator, the wording, the difficulty or the novelty of the questions.

## Supplying the last operation on development questions

The early scratch math model gave many unfinished answers. To see how much easier the last part of a solution is, consider only our 512-question GSM8K development split. Use the [exact annotation checker](equations.py) to require that each calculation is correct as written and that the last result is the final answer. Require that the final line is one binary operation on two nonnegative integers with a nonnegative integer result. This gives 380 items, with 99 additions, 129 subtractions, 67 multiplications and 85 divisions. We fixed this subset before conditioning the models on any reference steps.

Compare three observations on the same items.

1. Retrieve the ordinary, unassisted greedy correctness from the audited 512-token run.
2. Append the opening reasoning tag and the last equation up through the equals sign, with the two numbers and operator supplied. Greedily continue for up to 24 tokens. Read only a leading numeric value and reject clearly unfinished arithmetic. Missing numbers count as errors.
3. Also supply all preceding checked arithmetic lines in order and repeat that last-step measurement.

Show how often the target already appeared as a digit sequence in the question or supplied trace. Report the other cases separately. The original question stays in all prompts. The format differs from many natural-language explanations and one training variant explicitly uses short traces. The last two measurements are assisted completion tasks and can benefit from copying or memorization. A difference from ordinary answering cannot be interpreted as a count of errors in choosing a plan. Keep all three measures separate from the primary test and from selection.

### More questions with short explanations

The supplied-equation check suggests testing whether additional practice picking a sequence of operations helps unassisted answers. In a separate comparison on rephrased training questions, use the short checked annotations from their original GSM8K questions. Keep the original explanation in any case that fails a check. Test this on the same parent, with the same learning rate and other sources as the unmodified rewrite pool. Record changes in tokens, predictions, updates and time along with the two development scores. The exercise tests a change of training target and its effects on training exposure. It cannot prove that a model learned to plan.

## Selecting one combined checkpoint per family

Before evaluating any blend, keep the fresh models and derivatives of the public checkpoint in two families. In a given family, train a science specialist and a math specialist on the same parent. For joint use, begin with the math specialist and add 0.25, 0.50 or 0.75 times the change from the parent to the science specialist. This yields three ordinary checkpoints with the same parameter count as the parent. If retention training comes within one percentage point of the highest science development result, use the science update with less text degradation among those within one point.

The math branch follows the two-set rule above, preferring the OpenMath check when the sets disagree. Where two variants tie on that check, use their GSM8K development performance. Within this three-coefficient comparison, prefer the candidate with the smallest worst deficit in percentage points relative to the two contributing models, using the science mean and OpenMath check. A gain on one task counts as zero deficit there. Break ties with lower mean language loss. Show all measured coefficients, GSM8K development results and text degradation, even when no combination keeps both gains. A combined result always uses one checkpoint for both tests.

Each family may also have a separate science specialist and math specialist chosen on their respective development scores. An initial scratch model, any paired training control and the public checkpoint are references. A comparison of specialists does not measure what one network can achieve on both tasks. All official comparisons share a single selection receipt.

## Near matches in math prompts

Our exact scan found no protected prompt in the prepared math supervision. As a secondary sensitivity check, compare the user part of every stored math prompt to the protected questions, including the OpenMath and GSM8K development splits. Use the model tokenizer on both sides and remove the common chat instructions. Normalize case, Unicode and whitespace. Replace digit sequences including decimal and grouped forms by one symbol and drop punctuation. Compare sets of consecutive three-word sequences.

Flag identical nonempty normalized word lists, including those that differ only in numbers. Also flag pairs whose sets have at least 10 distinct three-word sequences each and a Jaccard similarity of at least 0.50. Use an inverted index and exact set sizes. Record the protected question IDs and counts per source without reading any model predictions. For a secondary comparison remove the union of flagged items over all prepared math pools for both models, including any pools that the two models did not use. Keep the primary evaluation unchanged. This additional check concerns the supervised prompts only. It cannot account for unseen training data of the public checkpoint. A shared template can indicate a common type of problem rather than an identical solution.

## More opportunities to choose the next operation

On 380 development items with a usable last equation, the small baseline trained on the initial math mix answered 19 unaided and 248 with the final operation supplied. Try more worked problems with short intermediate steps. [TinyGSM](https://huggingface.co/datasets/TinyGSM/TinyGSM/tree/5049a7840fa546985eaae4c698d5daf6fdf7b47d) provides synthetic questions and example programs. Use only static arithmetic, with integer inputs, nonnegative intermediate results and exact division. Never run the programs. Require a matching question, a dependency path from every assignment to the result, and agreement between the numbers in the prompt and the numbers used. These checks cannot guarantee that the example program represents the problem correctly.

Use a fixed subset of four public shards. Remove close matches to protected questions using the previous near-match rule, check the packed tokens for exact matches and keep at most one example per normalized number template. Separately record how many questions involve one, two or more operations. Test arithmetic-only solutions and solutions with labels derived from variable names over the same selected items. Compare unassisted performance, missing answers, text loss and resource use. The longer responses change the optimizer step count. Keep the official scores sealed throughout development.

## Does a faster cache help when we train on sampled answers?

The timing study forced identical continuations through the two cache formats. Test a different question by actually updating the policy. Start two independent copies of the release with identical seeds, prompts and order. Use the same Triton decode routine with BF16 or E4M3 key and value storage. Keep the model, optimizer, prefill and supervised evaluation precision unchanged. Sampling can diverge even when the random streams start at the same seed. Report both the time spent generating and the time for the full loop, plus the differences in output lengths and update sizes.

Use [REINFORCE with a leave-one-out baseline](https://arxiv.org/abs/2402.14740). Sample four answers to each of 8,192 distinct training prompts from GSM8K, the answer-agreement pool and Orca-Math. Exclude protected prompts and near matches first. Use temperature one, the complete vocabulary, a limit of 320 generated positions and 128 questions per update. Make one update from each new batch of 512 completions. No response is reused for training.

Award one point for an exact normalized answer in the expected reasoning and final answer format with an explicit stop, and zero otherwise. Subtract the mean reward of the other three attempts from each reward. Multiply that advantage by the sum of the response token log probabilities, including the actual stop when present. Divide the negative sum over a batch by the fixed number of attempts times 128. Groups with identical rewards contribute zero. Use AdamW with peak rate 0.000002, the supervised schedule, global norm clipping at 1 and no weight decay. All gradient calculations use the ordinary full-sequence BF16 autocast path. With FP8 storage the sampling distribution differs from the distribution used to score actions. This is an approximation without an importance correction.

Verify the local prompts, draws, rewards and selected token counts independently of the loss log. Score both finished checkpoints on the two math development splits using the same BF16 greedy decoder. This exploratory comparison can reveal a practical cost or a large instability. A difference between two stochastic runs cannot establish that one cache leads to a better policy. Use BF16 for the main comparisons. Keep any throughput follow-ups, repeated seeds and changes of learning rate separate.

### Fresh arithmetic problems or repeated examples

The first four TinyGSM shards support a comparison of concise traces and named steps on 262,144 prompts. Start two copies of the longer scratch model at the same peak learning rate of 0.0002. Include the same additional pools in each arm, with two copies of the shortened original GSM8K training data, the agreement examples and the shortened rephrased questions. Use the OpenMath development set to choose between the trace styles and GSM8K development to break a tie.

Test whether increasing the number of different examples helps on the same parent. Give both models 1,048,576 arithmetic examples, plus four copies of those additional pools. One sees the first 262,144 arithmetic prompts four times. The other sees those prompts once and 786,432 new ones from the remaining thirteen shards once. Use the same trace style, seed, learning rate and batching algorithm. Use explicit multipliers on the pools, then shuffle across all examples before grouping them. Both arms have the same number of one-step, two-step and longer problems. The exact lengths, number of labels, distribution within the longer group and resulting steps may vary.

Exclude all templates used in the first set when drawing the additional examples. Repeat the numerical and overlap checks, including a separate check of the decoded prompts across both sets. Log the actual total input positions, supervised positions, updates, time, development accuracy and retained text loss. This is a comparison of ways to spend a fixed number of training examples. Differences in the shards, including wording and difficulty, can still contribute to the result.

### Repeating the online timing in the reverse order

Before the first online update, add a second timing pair with seed 7331. The execution order is BF16 followed by FP8 at seed 1337, then FP8 followed by BF16 at seed 7331. This balances which format runs first. Each pair draws the same prompts in the same order within its seed. The seeds can give different questions. Keep the second pair and the FP8 measurements as replication and timing evidence. Only the original BF16 arm is eligible for model selection from these four.

For each arm, count real sampled actions through the first stop and total token slots the decoder computed, including the first sampled token. Batched generation checks for completion every 16 steps. A finished row keeps using compute until the whole batch ends or reaches the cap. Check these counts against the retained outputs. Report useful actions per second of generation and attempts per second of total loop time. Pool both pairs by summing counts and times. Also show individual results and a second comparison dropping the first four updates per run. Retain both early losses and compilation time for the primary comparison.

### When short answers finish

After the first pair at seed 1337, we observed that about 41% of the output slots mattered. A row that ended at token 80 could remain in the batch for 240 more steps.

Measure one possible alternative on the archived BF16 trajectories. Freeze the public parent. Use the same prompts, first answer tokens, full prefixes, stop states and output lengths for four timed cases. Cross the two cache formats with the two batching choices. In the first, keep 512 rows up to the last completion. In the second, whenever all unfinished rows fit into a smaller batch at a 16-token check, gather the required states, cache bytes and any scales. Use the smallest of 32, 64, 128, 256 or 512 that fits. Keep enough finished rows to fill any extra space in that batch. Restore the original order of all responses.

Use the first four batches to warm up the CUDA graphs, then measure the next 24. In each block of four batches, time each case once in each ordinal position, with every ordered pair of cases adjacent once. Measure from prefill through the return of ordered token lists, including sampling over the whole vocabulary, gathering caches and restoring the order. At every position replace the sample with the archived action, so all variants see identical next inputs. Require the output tokens and stopping positions to equal the archive and verify work counts from the response lengths.

Report actions per second over the measured batches, the fraction of computed slots retained, the number of paired wins and changes for each cache format separately. This isolates generation speed on these lengths and prompts. It does not measure end-to-end policy training, and it cannot establish that newly sampled answers would be identical after shrinking a batch.

### Sampling additional questions

The BF16 run at 8,192 questions started from the published checkpoint and changed performance in opposite directions on the two math development sets. Test whether more learning at the same peak rate helps. Start again from the public parent with 16,384 questions drawn from the original three eligible pools and then 32,768 with the augmented GSM8K problems added. Use a single pass at seed 1337 and BF16 cache. Log realized prompt hashes, answer lengths and the number of mixed groups. Longer runs change the sampled questions and schedule and cannot isolate the effect of length.

Compare to the unmodified release and to the first BF16 experiment. To disentangle the learning rate from length, if the 16,384 run answers more OpenMath development questions correctly than the release, also try the same prompts and seed with a peak rate of 0.000005. Measure both unassisted math development scores and text retention. For a scratch model given the arithmetic fits, consider the same 16,384-prompt training with a peak rate of 0.000005. Additional data do not enter held-out scoring.

If the saved-trajectory comparison increases BF16 throughput, use a minimum width of 32 for the additional runs. This changes the sampling stream relative to the original 8,192-question trial once the first batch shrinks. In that case, first run a fresh 8,192-question BF16 control at the smaller widths, reporting elapsed time, realized useful fraction, sampled tokens and memory. Reserve that additional control for timing. Keep the same planned control, learning and archive checks from the first online study.

### A gap in the arithmetic data

In a training-only probe on 40,000 TinyGSM records, our integer parser accepted 8,724. It first rejected 8,702 at the constant check and 7,683 at division. The first group included 4,559 prompts that mentioned a percentage. Test a distinct collection where a solution may use exact decimal quantities. This includes a visible fraction in an intermediate result, a monetary amount or a decimal interpretation of a percentage.

Use the same restricted grammar of assignments and arithmetic as before. Parse literal text to rational numbers. Allow a decimal only when every intermediate answer can be displayed exactly using at most four decimal places. Keep floor division only when it divides evenly. Require positive integer final answers, at least two different numbers in the question and at least one nonintegral operand in the arithmetic. Do not invoke an interpreter on examples. Exclude known protected questions and templates from the first two arithmetic collections.

For a comparison choose fresh integer examples from the same sources, matching the distribution of one through seven arithmetic operations exactly. Select the same number on each side up to 262,144 per side using only the available supply and training metadata. Use the same target style chosen on development for the earlier study. Starting at the stronger of the repeated and fresh collections, give both copies another pass over their new problems plus two copies of the checked short GSM8K training pool, the agreement pool and the shortened rephrased questions. Use the same optimizer, schedule and peak rate of 0.00005.

Report both math development sets, text loss, work and time. Separately show behavior on development prompts containing a written decimal quantity, a fraction, a percentage or words such as “quarter” and “half”. Keep this diagnostic outside selection. Matching the number of arithmetic steps cannot control for topic, wording, token counts or the teacher's errors.

## Roles for the final comparison

Before scoring the longer model or opening any test set, fix the remaining details of the comparison. The two headline challengers are the combined checkpoint learned from scratch and the combined checkpoint derived from the public release. Use the exact same weights on both primary tests for each challenger. The unmodified released weights are the reference. Any separate specialists and the paired small-data controls are diagnostic comparisons. A gain of one specialist on each task does not constitute a win by one checkpoint.

Apply the development rule for the three coefficients independently for each parent. If a continued pretraining model also qualifies under the [continuation plan](PROTOCOL.md#learning-from-500m-familiar-or-fresh-positions), compare its chosen blend with H01's chosen blend. Among candidates within one point of the highest science development score, prefer the one solving more OpenMath problems. Break ties by GSM8K development and then by smaller text loss. For the individual specialist comparisons use the highest science development mean and the previously specified math ranking. Keep all development scores available.

Report the score differences and pointwise paired 95% intervals. As a sensitivity check on the four headline differences (two models, science and GSM8K), also show Bonferroni-adjusted bootstrap intervals at 98.75%, using 100,000 paired draws and seed 17431. Assign equal weight to the three science tasks independently of their sizes. Each bootstrap draw resamples within a task using the same questions for both models. The wider intervals still condition on the selected checkpoints. They do not quantify the variation from restarting the training process.

Compare MATH-500 and transfer tasks separately. A science gain alone is a science result. A claim that one challenger improved both headline measures needs both changes to be positive, with intervals excluding zero. Show when a conclusion is sensitive to the wider intervals or to removal of overlapping prompts. Include a distinct line for lifetime pretraining positions, since adding a 500M continuation after H01 means three billion positions, and the upstream release already used twenty billion before its own post-training.

### Changing only the numbers in practice problems

Before training the first TinyGSM model, add a third comparison with the same total budget as four passes over the first 262,144 questions. The question is how much a model can learn by seeing familiar wording with different correct answers. Hold the trace style fixed using the original 262,144-question comparison. The repeated and fresh arms still determine the parent for the integer and decimal comparison.

Keep the first copy unchanged. For up to three more copies of a question, change a single integer that occurs once in its wording and once as a literal in its static arithmetic program. Recalculate the steps and answer with exact arithmetic. Require a different positive final answer, unchanged relationships among the original quantities, identical widths and no change to any token outside the digits in either style. Skip cases involving percentages, dates, some common units, ambiguous numbers or possible changes to the implied problem. Use the unchanged copy wherever we have no acceptable substitution. Neither the original generator nor this filter guarantees semantic correctness.

Compare the decoded questions to the protected questions and run the exact overlap audit. Match the entire sequence of per-step positions, answer labels, learning rates and example identities modulo the replacements to the repeated arm. Proceed if at least a quarter of the 786,432 slots after the first copy contain a distinct replacement. Keep all other pools, optimizer and initial weights identical. This arm is eligible for the same math shortlist. Report both math development sets, language loss, elapsed time and the fraction of practice questions changed.

For a separate diagnostic on the repeated, fresh and changed-number arms, put aside 1,024 extra pairs of original and changed questions from unused TinyGSM templates. Exclude the questions and number-normalized templates in the arithmetic training pools. Apply the same validation rules as for the replacements. Score one greedy response per prompt. Report accuracy on the two versions, the fraction of pairs answered correctly twice, and how often two parseable answers stayed equal despite differing targets. Compare those outcomes with a paired bootstrap indexed by problem pair. Do not use this diagnostic in model selection. It measures sensitivity on a particular generator and subset of questions.

## Retaining text predictions during extended arithmetic practice

The first scratch math fit took the four-domain text loss from 2.70 to 3.66 after only 15.6M input positions. The large arithmetic comparison will use about ten times as many. Before beginning it, plan two matched checks of the retention objective on H01.

1. After choosing between plain and named steps on the first 262,144 arithmetic examples, repeat the chosen trial. Add 0.5 times the forward KL from H01 on the same sampled text stream as in the science retention study.
2. After comparing repeated, fresh and numerically altered practice at 1,048,576 examples, apply the same intervention to the strongest of those three. Choose the unanchored control using OpenMath development accuracy, then GSM8K development accuracy and then lower text loss. Start again from H01. The separate integer and decimal comparison still starts from the best of the two original unanchored repeated and fresh runs.

In each pair preserve the model, seed, prompt and answer tokens, training order, 0.0002 peak rate and batch limits. Report replay positions and sampled targets separately. Measure both arithmetic development scores, four-domain text loss and the science development change for each pair. Use the original math ordering among all eligible arithmetic fits for the specialist. This keeps a reading improvement from being mistaken for an improvement on word problems.

### Timing the extra training work

For the longer fits, measure an optional implementation of the extra forward and backward passes with CUDA graphs. Check that each graph uses the current text, model weights, accumulated gradients and document boundaries. Retain an eager path. Compare paired 56-update prefixes from the same parent on identical small supervision batches, including the same replay targets and KL weight. Report the time for all steps, the last 50 steps, gradient and loss differences and memory. Only use the faster path for longer retention fits after checking numerical agreement and sufficient device memory. This timing study has no role in checkpoint selection.

## Similar science questions and passages

The supervised science preparation excluded protected questions by normalized identity and used the shared blocked text anchors. As a sensitivity check, compare the actual prompts of all 27,183 retained examples against science development and test questions. Check question stems and supplied supporting passages separately. For the audit, read only the question and support columns on the held-out side.

Use the existing math similarity rule. Count literal matches after normalization, identical word sequences after masking numbers and punctuation, and pairs where both strings have at least ten distinct word trigrams and their trigram sets have Jaccard similarity of at least one half. Ignore empty passages. This can flag harmless textbook boilerplate and miss paraphrases.

Keep all questions in the primary scores. In a secondary comparison apply the same exclusions to all models. Remove the union of these matches and exact prompt hits in the three pilot streams, the long stream and both continuation streams. On the math side apply the corresponding union with the math prompt audit. Report the retained counts and paired differences for the two challengers. Unknown exposure in the public weights remains a limitation even after this check.

### Interpreting the control models

Freeze a small set of diagnostic comparisons along with the required finalists. They give context for the two primary comparisons and stay out of model selection. Use development data alone for every selection. Each row below describes additional roles for `climb.selection`. The final receipt records the exact name and weight digest for each.

| Suite | Diagnostic roles | Interpretation |
|---|---|---|
| Choice | `pilot`, `quota`, `rates`, `routing` | A01, B01, G08 and G09 show the effect of changing source quotas, optimizer rates and routed residuals in sequence at 500M positions. |
| Choice | `longer`, `continued` | H01 and the qualifying J parent chosen by the development rule give a base measurement before task training. |
| Choice | `pilot_science`, `quota_science` | Apply the same science questions and settings to A01 and B01. |
| Math | `pilot_math`, `quota_math` | Apply the same math questions and settings to A01 and B01. |
| Math | `stories`, `public_control` | On B01, compare the extra arithmetic stories with public examples matched for training positions and the total count of assistant labels. |

Use all official items for the primary results. For the paired small-data controls, report intervals conditional on the questions and weights. The two J runs share a parent and the selected J model has the benefit of an extra 500M positions. A comparison with H01 does not isolate data novelty. For that use the direct J02 versus J01 contrast on development data.

## Do short solutions have the same effect across question styles?

In the initial math comparison, shortening the original 6,961 GSM8K solutions changed the release-based model from 159 correct development answers to 120 on GSM8K and from 216 to 217 on OpenMath. This motivated a larger matched comparison, specified before the first result from the mixed collection of 70,591 examples.

For each parent (the released model and H01), compare four versions of the same training set. Use two copies of the original GSM8K training problems, then the agreement examples, 23,245 rewrites, the augmented GSM pool, hosted stories and Orca examples. Independently vary the solution style for the originals and the rewrites. Use either their original explanations or the checked short replacements, keeping the original where shortening failed. Keep the seed, prompt order within the pools, epochs, peak learning rate and other settings fixed within a parent. The original run on the release with shortened GSM and unmodified rewrites is R03. R05 shortens both. H01’s compact run shortens both. The two parents use different rates and only the release comparison uses a text penalty.

Estimate the change from shortening each source, averaging equally over the two versions of the other source. Also compare shortening both with shortening neither. The interaction subtracts the effect of shortening original solutions with unmodified rewrites from the corresponding effect with shortened rewrites. Use shared draws across the four decisions on each question for 10,000 paired bootstrap draws at seed 82521. Show numbers of correct answers, invalid responses, mean generated lengths, training budgets and retained text loss. Check that the training prompts match exactly and exclude protected near matches in a secondary analysis of accuracy. Sequence lengths, assistant targets, local sorting, step counts and time can change. Treat these as effects of training recipes and the interaction as exploratory.

Include each eligible model in the existing development ranking. The H01 selection still supplies the single recipe for transfer to the continued parent. No change to the official comparison or selection rules.

## How often should the learner revisit a question?

The first BF16 policy run used four attempts per question. About a quarter of its questions had at least one success and one failure. Our gradient estimator can use each attempt in those groups, and none in the others. Increasing the number of attempts in a group could produce more groups with a usable signal as a fraction of the total, while reducing the number of different questions in an update.

Before evaluating the longer online runs, fix a comparison on the public model. Use the first 16,384 distinct accepted questions from the shuffled four-source stream for the planned 32,768-question run. Keep all eight attempts per question. Make them either in groups of two over four passes, groups of four over two passes, or groups of eight in one pass. A new visit draws new answers from the current policy. Shuffle the same length-sorted batches again on each visit. Each learner makes 256 scheduled updates, with 512 completions per update and the same peak rate of 0.000002. Use seed 1337, the BF16 cache, a minimum of 32 live rows, the same temperature and stop limit, reward and leave-one-out estimator as before. Keep a single learning-rate schedule across all passes.

Verify the identities and multiplicities of the prompts, the updates and all 131,072 fresh attempts per run. Compare the share of attempts contributing to updates, unique questions that contributed, learner labels, elapsed time and both development scores. Compare the middle run with the separate four-draw run using 32,768 different questions once. The two sets have the same selection procedure. The latter includes 16,384 more problems. Grouping changes the length buckets, random draws, update order and actual number of tokens. These are exploratory comparisons of recipes with one seed and a fixed number of attempts.

If the best of the three 16,384-question recipes beats the unmodified release on OpenMath development, try it on all 32,768 questions with sixteen attempts per question. Use the group size selected by OpenMath, then GSM8K development, then lower text loss. Choose the rate between 0.000002 and 0.000005 by the same rule on the earlier one-pass three-source comparison, keeping 0.000002 if only that rate was run. This larger run tests the combined training recipe. Use the same two development scores and retention check. All these models enter the ordinary development ranking. The final comparison and the sealed tests are unchanged.

## Does predicting the right answer help beyond ranking the options?

Science training on H01 raised the mean score substantially, yet the number of correct development answers on ARC-Challenge stayed at 74 of 299 after the first ordinary fit. The science loss asks the model both to rank a correct option above the distractors and to predict its tokens. We can remove the second term while keeping every option in the ranking objective. We also want to know if another pass over the training set helps on questions that require answering without a supporting passage.

Use both H01 and the published parent. Keep the text retention weight at two. The existing retained models trained for one pass with a 0.4 coefficient on the negative log likelihood of the right answer. Repeat this with a coefficient of zero. On fresh copies of each parent run both versions for two passes, sharing one learning-rate schedule over those passes. Keep the same peak rates, ordered source list, supervised batches, seed, optimizer, retrieval of text for the extra loss and all other settings within each matched pair. Check that each pair consumed identical inputs, answer labels, rates and replay positions step by step. The zero coefficient still computes and logs the answer loss.

For each parent compare the change from dropping the extra likelihood term within each duration, and the change from doubling the exposures at each coefficient. Report all three task scores, the science mean, text loss and training time. As a diagnostic use the equally weighted mean of the two ARC scores. Provide paired intervals using the same questions for all four runs, sampled independently by task. Longer training changes the schedule, total replay and the number of optimizer steps. Intervals describe variation over questions for these particular runs. Use the existing development ranking and one-point retention rule for all eight models. Keep the same H01-to-continuation transfer and final test protocol.

## Which lesson should come last?

On H01 the mixed 70,591-example lesson with full solutions yielded 45 correct answers on GSM8K development and 114 on the OpenMath check. Shortening solutions in both the originals and rewrites yielded 66 and 97, respectively. This led us to ask whether extra practice on simpler problems would help with the long explanations, and how much would depend on what the model saw last.

Before starting TinyGSM training, plan a matched order comparison on H01. Select the arithmetic lesson by the existing rule among the three unanchored runs with 1,048,576 practice items. Compare these two paths.

1. Start with that complete arithmetic run. Then train once on the 70,591 examples with full solutions, at a peak rate of 0.00005.
2. From H01, train on the same full solutions with that same lower rate first. Then run the selected arithmetic lesson with its original 0.0002 peak rate.

Reset the optimizer before each stage and use seed 1337 throughout. Keep the LR schedule attached to its lesson in both orders. Require each lesson to have the same prompt and response files, per-update examples, input and supervised token counts, learning rates and group order in both paths. Use no retention penalty in this comparison. It tests the order of whole training stages, including each stage's learning rate. A different assignment of rates could change the result.

Compare full solutions last against practice last on both development sets, missing answers and text retention. Also train the forward path with solutions shortened in both pools in the last stage. Contrast that with the forward path with full solutions and with the arithmetic run alone. Use the ordinary math development ranking on all eligible fits, including the intermediate model. Keep the same rules for transfer and the final comparison.

## How much of the arithmetic gain requires pretraining?

After 262,144 TinyGSM problems and the other short training pools, H01 with plain calculations solved 146 of 512 GSM8K development questions and 291 of 1,024 OpenMath questions. How much of that result can we reach on a base model trained for 500M positions? Use the already specified choice of plain or labeled calculations. Retain the initial pass with 307,389 examples, the same prompt and label files, seed, order, batch sizes and 0.0002 peak rate. Do this before selecting any test checkpoint.

Give that lesson to each of the following starting points.

- A new 72,903,699-parameter initialization using A01's recorded configuration, CPU generator and seed, without pretraining. This estimates what the math lesson can teach on its own. We did not store the original step-zero weights.
- A01, B01, G08 and G09. These trace the document sampling, token budget, rate and residual changes at the original 500M positions.
- K01. Compare G09 with K01 to change the mixture at 500M and K01 with the chosen H01 result to compare the two lengths on the same planned proportions. The long run changes the schedule and the documents.
- The released weights. Also try 0.00005 on that same parent to check for damage from too large a step. Include both in the existing development selection for the release family. The released model already had task training and much more pretraining.

Require the same data hashes, batch order, per-update exposure counts and learning rates for every equal-rate comparison. Use the rate ratio to check the lower-rate trial. Measure the two math development accuracies, missing answers, held-out text and active training time. Report the changes between successive scratch models using paired questions, both before and after the existing similar-prompt exclusions. Contrast the public derivatives with their own parent and with one another. This is a development study. The additional 500M fits and zero-pretraining control receive no official test roles and cannot change the scratch finalists.

## Could we spend those positions on the existing math questions?

The 307,389-example lesson with plain arithmetic raised H01's GSM8K development score from 66 to 146 relative to training on the compact mix. It also used a different selection of pools and over twice as many input positions. Check those changes in two steps, using the same H01 parent and the same peak rate, batch settings, optimizer, seed and single pass as the first TinyGSM arithmetic lesson.

First use only the three common sources. Train on the shortened original GSM8K pool twice, the agreement pool once and the shortened rewrites once. Compare this with the compact lesson, which also includes the remaining three sources, and with the plain TinyGSM lesson.

Then repeat examples from those same three pools to approximate the cost of the TinyGSM lesson. Search whole-pool counts of up to twelve per pool, retaining at least the common pool counts. Minimize the larger of the relative mismatches in total input positions and supervised labels. Break ties by the sum of those mismatches, then the repetition counts in source order. Use only pool sizes and the plain fit's training totals to choose. This gives 11, 1 and 7 copies respectively. This control has fewer examples and a different number of updates. It tests how to spend a similar token budget, including the effects of problem variety, style and repeated exposure.

Report both math development sets, paired intervals, the similar-question exclusions, text loss and the realized work. Include both trials in the usual H01 math selection. Keep official roles unchanged.

## How strong should the reading penalty be?

After the first plain arithmetic lesson, the 0.5 penalty on changes to the parent's distributions prevented 94.5% of the increase in text loss. It cost 15 GSM8K and 34 OpenMath development answers. Repeating the unpenalized lesson four times raised the mean text loss from 2.2714 to 3.3850. This raises a question about the cost of weaker protection.

Make the existing choice among the three large unpenalized practice sets before starting a penalty comparison. Use the same winner for the planned 0.5 trial. If the unpenalized model's mean text loss rose by at least 0.1 nat relative to H01, also train with 0.05 and 0.005 on fresh copies of H01. Keep the same batches, order, replay windows, target positions, optimizer and rate schedule in all three regularized runs. The only intended difference among them is the coefficient of the additional objective.

Report the observed changes in text, science and both math development scores, training time and predicted targets. Use paired intervals for each coefficient versus the same unpenalized control. Include the extra models in the usual math development ordering. The integer and decimal comparison and the order comparison still use their previously specified unpenalized choices. These are exploratory development comparisons. Do not use a separate text threshold to pick a test candidate.

## Coverage of the prompt checks

The original near-match scan recorded a union over eleven math sources. The later TinyGSM builds separately verified the decoded prompt of each stored problem against the same protected questions. They rejected near matches, checked the full token streams for exact copies, then saved their own receipts. These sets contribute zero additional exclusions. Both trace styles for each collection appear in the exported counts and may share the same prompts.

During scoring, match the training data of each selected math model and its ancestors against those receipts. This includes the prompt sources used to sample answers for preference, rejection and online training. Keep the original union unchanged. A changed data digest, unverified variant or additional match makes the recorded sensitivity analysis invalid.

## Can one checkpoint keep its ordinary reading ability?

The main selection rule gives priority to two downstream accuracy measures. After the large arithmetic lesson we saw a 2.93-fold perplexity ratio to H01 without replay. A penalty of 0.5 brought that ratio down to 1.017, at a cost of 4.10 points on each math development set. Before trying the two weaker coefficients, add one separate practical check on H01. Keep the test plan and all official roles unchanged.

Use the four coefficients for the same expanded arithmetic lesson. Among the checkpoints whose geometric mean text perplexity rose at most 5% over H01, rank by OpenMath development, then by GSM8K development and then by mean text loss. Use this math checkpoint and the exact science branch chosen for the main H01 combination. Add the same three fractions of the science change as in the main comparison, reusing any identical results.

First require that a candidate is still within the 5% perplexity limit. Within that subset, minimize the worst deficit in the science mean and OpenMath score relative to the two specialists used here. Break ties by lower text loss and then lower coefficient. If all three combinations exceed the limit, report that outcome. Retain the original four-domain mean and all development scores. A 5% threshold is a practical choice for this experiment and does not guarantee general capability.

This check is exploratory. It uses no official task results. Freeze the main finalists before forming any extra combinations. Do not grant any extra model a test role or replace a frozen choice.

## Can mixed practice preserve both kinds of math?

We observed an interaction between the second lesson and whether a development prompt mentions a decimal or fraction. The decimal lesson gained 13 OpenMath answers among 341 such prompts and lost 41 elsewhere relative to the integer lesson. Before starting another fit, add a follow-up on two complementary 50/50 mixes. This is an exploratory study motivated by development scores.

Use the 262,144 decimal and 262,144 integer examples as prepared for the earlier comparison. Group by source shard and count of calculations. Randomly match within each group using seed 78221. Assign one member of each pair to each mixture. Balance the types within each group to within one, alternating the extra member across odd groups. Both new sets must have 131,072 decimal and 131,072 integer questions. Across the two sets each original example must occur exactly once. Preserve each token, prompt boundary and target. Check the stored records against the screened inputs.

Each trial starts from the same fresh-problem model used in the previous comparison. Keep the additional 45,245 examples, seed, peak rate, schedule rule and batch limit. Compare each to both original second lessons on the same development sets and prompts with or without markers. Include the same similarity exclusion. Report both mixtures, even if only one appears helpful. The two fits share a starting model and a common set of examples. They test how the choice of questions affects the result and are not independent training seeds.

These ordinary math candidates enter the same development-only shortlist as the existing whole-number and decimal fits. They add no official roles. Keep the previously selected arithmetic parent unchanged for the retention and order studies.

## More pretraining or more arithmetic?

We started with a budget of 500 million pretraining positions. The plain arithmetic lesson took six minutes in training steps on H01, and the extended lesson with fresh problems took 23 minutes. What could those 17 extra minutes buy the shorter model? Before starting the matched TinyGSM fits on 500M parents, define one extra development comparison if the remaining compute budget allows.

Use the verified K01 and H01 parents, trained from scratch with proportional token quotas at a ratio of one to five in both phases. The short lesson uses 262,144 TinyGSM problems plus 45,245 examples from the common pools. The long lesson uses 1,048,576 distinct TinyGSM problems and four copies of each common pool. Both use plain calculation traces. For each lesson hold the training data, example order, input and label counts per step, seed, optimizer and learning rate schedule fixed across parents. Use no retention penalty. K01 with the longer lesson is the only additional fit.

Compare the changes from each longer lesson and each longer pretraining run, and the cost of the two ways of extending K01. In particular compare short pretraining and long practice with long pretraining and short practice. On both development sets estimate the difference between the effects of the longer lesson on H01 and K01 using the same resampled questions for all four checkpoints. Also apply the same prompt similarity exclusions. Include text loss and summed times of pretraining and practice. A difference in the two ways of allocating time does not isolate a per-token effect. The longer runs change the examples as well as the number of updates.

This is a follow-up to the observed H01 results. Reuse both existing H01 fits. No extra test role, selection decision or change to the primary comparisons follows from this study.

## Does the same fine-tuning rate move two models equally far?

The original token-quota model B01 and the faster-learning G08 used the same 500M training file and the same architecture. With the identical arithmetic lesson at a peak of 0.0002, B01 solved 138 GSM8K and 311 OpenMath development questions, while G08 solved 117 and 238. G08 retained much lower text loss. Its input embedding started arithmetic training with 4.06 times the root mean square weight of B01. Its attention and feed-forward matrices had about 3.3 times the scale. The displacement from the pretrained model, divided by its initial norm, was about 2.5 to 3.7 times smaller in those groups.

Try two additional copies of the same 307,389-example lesson. Raise G08’s peak rate to 0.0006. Lower B01’s to 0.0002 divided by three. We chose a factor of three to approximate the gap in relative displacement. Do not change the optimizer, schedule shape, order, labels, data, seed or batch boundaries. Check each recorded rate against its schedule. The earlier comparison uses the common absolute rate. The new cross-model comparisons are the small B01 rate against the original G08 rate and the original B01 rate against the high G08 rate.

Measure the RMS of each group before the lesson, the RMS of the difference afterward and the ratio of those quantities. Count tied input and output weights once. Compare the math scores within each parent and across the two parents, both before and after the usual prompt similarity exclusions. Show the costs to text prediction on all four domains. A comparable change in weight norm need not have comparable effects on outputs. This check follows the observed gap, uses one training seed, and cannot choose a model or enter the official tests.

## Can the selected scratch recipe survive a second initialization?

The budget allows a second run of the longer pretraining and task pipeline. This check follows development experiments. The primary comparison, specialist choices, control models and rules above stand. Before opening any test scores, add one diagnostic role, `scratch_repeat`, to both suites on the single selection receipt. This role cannot replace a primary or specialist result. The rules below condition on the original development choice. The two initializations do not estimate the population distribution of scores across training runs.

1. Finish all original shortlists, transfers and three-coefficient comparisons. Write and commit the digest of the decision from `climb.finalists`. Before starting the new run also record its fixed recipe, including the chosen pretraining parent, all task stages and the coefficient. Leave all tests closed.
2. Repeat H01 using seed 7331 for model initialization and 1337 for the same data file. Use 2.5 billion positions, the original order, effective batches, optimizer rates and schedule. If and only if the selected combined scratch model has a continuation, repeat that continuation on the newly trained parent. Keep its pretraining seed at 7331 and use the same stream and schedule. No other continuation is eligible. Match exposure and verify the identity of the data and the learning rates at every step.
3. Apply the same two specialist recipes to this matching parent. Keep the original task seeds, settings, batch order and update counts. If the original chain includes training on sampled answers, match the questions and sampling policy. The answers and rewards are expected to change. Use the same blend coefficient, with no search or further tuning. Evaluate the resulting combined model on the same development sets, ordinary text and official tasks as the first model. Report divergent results too.
4. Compare the repeat against both the published checkpoint and the original selection. Use the same paired questions, filtering, metrics and 95% intervals as for other diagnostics. Show the scores separately for each initialization. Keep the four adjusted primary intervals unchanged. We will describe replication of a positive primary gain only if the repeat also has a positive difference with a pointwise interval above zero on that measure. Show any sensitivity to exclusions.
