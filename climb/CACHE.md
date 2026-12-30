# A decoding speed check on the 4090

The 500M pretraining jobs score every next token in a batch. They use no persistent decoding cache. Sampling the next answer during post-training does use a cache. During the first 4,096-prompt experiment, the 128-sequence decoder was often busy at roughly 180 watts while leaving most of the device memory free. This motivates a separate speed test. Keep benchmark kernels out of official task evaluation.

[NeMo RL describes per-token and per-head KV scaling](https://docs.nvidia.com/nemo/rl/nightly/guides/quantization-aware-rl) as an option for vLLM rollout storage. [The verl team](https://verl.readthedocs.io/en/latest/low_precision/fp8.html) reports 164 seconds of generation per step with its FP8 stack and 143 seconds after enabling FP8 cache storage on an eight-H20 run of Qwen3-30B-A3B. Total step time was 376 versus 357 seconds. That run used unit scales and had a larger policy mismatch. This is motivation for a local measurement, with different hardware, precision, scale granularity and model size. It does not tell us how common this configuration is.

## Design

Measure a sequence of decode steps near a fixed context limit. Keep the same known input tokens, order, sequence count, context lengths, weights and selection rule across implementations. Include projections, attention, cache writes, the model head and token selection in the timing. Exclude prefill, compilation, graph setup and loading the fixed prefixes. Use ordinary BF16 model weights for every implementation. Pair times and report peak memory and the actual cache size including scales.

1. Use the existing PyTorch BF16 grouped-attention decoder as a reference.
2. Measure a specialized grouped-attention implementation with BF16 storage.
3. With the same specialized implementation, store keys and values as E4M3 FP8 with separate scales for each token and key/value head. Convert back for attention. This isolates cache storage within the specialized implementation. It also includes the extra quantization and dequantization work.

At minimum include a short context at batch 128, a larger batch at that context and a 2,048-token case. Measure distributions at matched positions by checking top-one agreement and forward KL relative to the existing BF16 decoder. Report agreement between the two specialized variants too. The next model input comes from the same training file in all cases, so these measurements do not compound sampling divergence or count a shorter output as a speed gain.

The result measures decode throughput on the stated workload. It cannot predict end-to-end RL speed, pass rates, or convergence. Do not use its output as additional supervised data. No official test examples enter the benchmark.
