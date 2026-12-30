# A proposed 10 billion token mixture

This is a planning document for a future run on a model with roughly 73 million parameters. The 500M pilots and the separate 2.5B stream have their own data files. The figures below describe a new 10B-position file, including end-of-document tokens. Supervised examples and policy optimization would use a separate budget.

The first 7B positions emphasize general language, textbooks and clean code. The last 3B allocate more of the budget to math and worked solutions. Keep a substantial share of educational prose and ordinary code in both phases. Weight sources by tokens. Use whole documents where possible, draw among the remaining quotas with an adjustment for mean document length and truncate the final document of each quota at an end marker. The [packer](mix.py) implements the sampling rule.

## Targets by source

| Source | First 7B | Last 3B | Overall | Millions of tokens |
|---|---:|---:|---:|---:|
| FineWeb-Edu | 37% | 22% | 32.50% | 3,250 |
| FineMath 4+ | 9% | 25% | 13.80% | 1,380 |
| FineWeb-Edu deduplicated, SmolLM-Corpus | 12% | 8% | 10.80% | 1,080 |
| Cosmopedia v2 textbooks, SmolLM-Corpus | 10% | 9% | 9.70% | 970 |
| Stack V2 Edu, Common Pile | 9% | 8% | 8.70% | 870 |
| FineMath 3+ | 5% | 5% | 5.00% | 500 |
| Wikipedia, Dolmino | 5% | 3% | 4.40% | 440 |
| OpenWebMath | 3% | 6% | 3.90% | 390 |
| OpenCodeReasoning | 1.5% | 5% | 2.55% | 255 |
| Cosmopedia | 3% | 1% | 2.40% | 240 |
| peS2o, Dolmino | 2% | 0% | 1.40% | 140 |
| Stack Exchange, Dolmino | 1.5% | 0% | 1.05% | 105 |
| Llama-Nemotron Math | 0% | 3% | 0.90% | 90 |
| Algebraic Stack | 1% | 0% | 0.70% | 70 |
| arXiv, Common Pile | 1% | 0% | 0.70% | 70 |
| Llama-Nemotron Code | 0% | 2% | 0.60% | 60 |
| Generated integer exercises | 0% | 1% | 0.30% | 30 |
| NaturalReasoning | 0% | 1% | 0.30% | 30 |
| Llama-Nemotron Science | 0% | 1% | 0.30% | 30 |
| **Total** | **100%** | **100%** | **100%** | **10,000** |

The 2.5B stream already budgets 30M tokens for [generated exercises](exercises.py). Retain that absolute budget until a controlled test shows that repeating the templates with new numbers continues to pay off. Move the 90M positions freed by the cap into textbook material. The [report generator](report.py) computes the targets from the checked 2.5B counts and exports a separate `data/plan_10b.csv` with links to the source revisions. The table is a proposal. No optimization study established these exact percentages.

## How to build a fresh stream

1. Use the [source manifest](sources.json) and [additional shard list](extra_shards.json) as a starting point. Check each dataset's terms and record every newly selected file, revision and digest. Spread the requests across the available shards. The current lists were sized for smaller runs.
2. Keep text validation documents and all task questions separate before filtering. Remove normalized question matches and protected word anchors, and scan the packed file again for exact token matches. Review short matches separately. This cannot detect every paraphrase.
3. Reject malformed records, tokenizer control strings and exact duplicates within sources. Deduplicate across sources before counting available supply. In particular, a new file in FineMath 3+ can repeat material from FineMath 4+. Give the higher-quality source priority. Check both FineWeb collections the same way.
4. Group near-identical articles using overlapping word sequences. Review large groups, headers and templated instructions separately. A repeated code block or equation can be useful. Sample [earlier passage matches](PROTOCOL.md#repeated-passages-within-one-training-stream) after packing and inspect the source pairs contributing the most long matches.
5. Use the exact tokenizer for the target model. Track token totals, document counts, length distributions, masked boundary labels, filters, truncations and source exhaustion by phase. Add fresh shards if a quota is short. The CSV's minimum shortfalls are computed before cross-source deduplication, so they are lower bounds on additional usable tokens.
6. Keep test accuracy sealed until selecting a candidate. Compare a smaller pilot against the measured token-quota control with the same model, optimizer, token budget and evaluation windows. Track all four losses, downstream development scores and time. A lower training loss immediately after a mixture change is ambiguous.

The [2.5B preparation command](long_mix.py) uses a different schedule and a smaller set of inputs. Raising its token count alone cannot produce this proposal. Plan for 20,000,000,002 bytes for one packed uint16 stream and its final lookahead token, in addition to source data, indices, temporary files and checkpoints.
