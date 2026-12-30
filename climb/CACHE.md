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

## Reproduce

Follow the [setup instructions](README.md) through preparation of the quota stream and the released model. Use an Ada or newer GPU with native E4M3 conversion and space for all three caches. The configurations below target a 24 GiB RTX 4090. Give each rerun a fresh name.

```bash
python -m pytest -q tests/test_cache_bench.py tests/test_kv_kernel.py
TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/test_kv_kernel.py
python -m climb.cache_bench --name kv-128x512 --batch 128 --capacity 512
python -m climb.cache_bench --name kv-512x512 --batch 512 --capacity 512
python -m climb.cache_bench --name kv-128x2048 --batch 128 --capacity 2048
python -m climb.cache_bench --name kv-256x2048 --batch 256 --capacity 2048
python -m climb.cache_bench --name kv-1024x512 --batch 1024 --capacity 512
python -m climb.cache_bench --name kv-16x512 --batch 16 --capacity 512
```

Allow W&B to finish indexing the runs. Then check the training-stream digest, model digest, exact input subset, timing order, per-round metrics and summaries. The online flag also reads back every timing record and the result from W&B.

```bash
for shape in 128x512 512x512 128x2048 256x2048 1024x512 16x512
do
    CUDA_VISIBLE_DEVICES="" python -m climb.cache_bench --name "kv-$shape" --verify --online
done
```

Start with a shared prefix, then warm up for 16 tokens and time the final 144 tokens in nine 16-token blocks. The 512 setting therefore covers attention lengths 369–512. At 2,048 it covers 1,905–2,048. Each method goes first three times, second three times and last three times. All three compute the full output projection and argmax, and copy the prescribed next input on device. Compare distributions at the last position of each block. These are correlated observations from the same sequences.

Report total decoded positions divided by total measured time. For a fixed workload the field `fp8_vs_bf16/speedup` is the BF16 elapsed time divided by the FP8 elapsed time, minus one. For each position the BF16 cache holds 20 layers × 2 arrays × 2 KV heads × 64 elements × 2 bytes = 10,240 bytes. E4M3 stores 64 bytes plus a two-byte scale per vector, or 5,280 bytes per position. All layers have full-capacity allocations even when only a local window is read. The peak allocation metric includes all three methods, prefill and comparison buffers together. It cannot estimate memory available in a single-backend deployment.

### Why the conversion is explicit

On the test card the default cast lowered to a truncating FP32-to-FP16 conversion followed by round-to-nearest E4M3. For example, a scaled value near 50.011 should round to 52. Passing through 50 first creates a tie and produces 48. The append kernel uses round-to-nearest division and a direct, saturating conversion from FP32 to E4M3. The CUDA regression test checks the bits of the payload against PyTorch, plus every stored scale, and checks attention against a reference using those decompressed values.

## Repeat with a different set of histories

The first measurements varied with sequence count and context length. As a replication, use a second set of random input documents and a different balanced order for the same three methods. Reverse the order of the six shapes as well. The seed changes the sample and execution order. It does not change the published model weights.

```bash
python -m climb.cache_bench --name kv-16x512-second --batch 16 --capacity 512 --seed 38345
python -m climb.cache_bench --name kv-1024x512-second --batch 1024 --capacity 512 --seed 38345
python -m climb.cache_bench --name kv-256x2048-second --batch 256 --capacity 2048 --seed 38345
python -m climb.cache_bench --name kv-128x2048-second --batch 128 --capacity 2048 --seed 38345
python -m climb.cache_bench --name kv-512x512-second --batch 512 --capacity 512 --seed 38345
python -m climb.cache_bench --name kv-128x512-second --batch 128 --capacity 512 --seed 38345
```

Use the same verification loop with `--name "kv-$shape-second"`. Inspect each series separately. For a pooled estimate at one shape, divide the sum of the positions by the sum of the measured seconds for each backend. Compare those two throughputs. Report both sets of results for smaller changes where the direction can vary. Greedy agreement is the fraction of matches across all compared positions. Decoding follows the same prescribed history for each method within a trial.
