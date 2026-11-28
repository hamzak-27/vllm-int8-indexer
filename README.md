# INT8 indexer logits for DeepSeek Sparse Attention on GPUs without FP8

Work toward an INT8 option for vLLM's DSA indexer K-cache (`--indexer-kv-dtype int8`), as a follow-up to
[vLLM PR #68633](https://github.com/vllm-project/vllm/pull/68633). That PR runs DeepSeek-V3.2-style models on
A100-class GPUs by keeping the FP8 cache and decoding E4M3 in software. This repo tests the alternative: store
the same 132 bytes per token as INT8 and use INT8 tensor cores directly. Discussion: vLLM issue
[#66960](https://github.com/vllm-project/vllm/issues/66960).

## Why INT8
- **Accuracy.** On DeepSeek-V3.2's real layers 0-3, with no rotation (vLLM's path), INT8 loses 0.20-0.62% of the
  top-2048 tokens vs 0.59-1.71% for FP8 with power-of-two scales: 2.6-4.1x fewer, in 16/16 windows
  ([kernels/turing](https://github.com/hamzak-27/deepseek-v32-gtx1650), `results/ds_layers.json`).
- **Speed (to measure).** No software decode in the inner loop, and A100 INT8 tensor cores run at 2x the
  bf16 rate.
- **Precedent.** SGLang merged an INT8 indexer cache for Ascend (#42224, `--indexer-kv-cache-dtype int8`).

## Files
| File | What it is |
|---|---|
| `mqa_logits_triton.py` | **The PR candidate:** #68633's kernels with an INT8 cache option (`KV_INT8`, chosen by `q.dtype == int8`), as the reviewer asked: one indexer path, +45/-12 lines. |
| `int8_mqa_logits.py` | `int8_mqa_logits_triton` (prefill), `int8_paged_mqa_logits_triton` (decode). Same arguments, grid, tiles and page layout as #68633; int8 `tl.dot` -> int32. |
| `fp8_mqa_logits_pr68633.py` | #68633's FP8 kernels, vendored unchanged (imports only) as the baseline. |
| `quant.py` | INT8 / FP8-ue8m0 quantize helpers (q scale folded into head weights), paged-cache builders, float64 reference. |
| `test_mqa_logits.py`, `test_paged_uniform.py` | Kernels vs float64 reference; paged == contiguous. |
| `bench.py`, `bench_colab.ipynb` | Timing on V3.2 shapes (64 heads, dim 128), writes `results/bench_<gpu>.json`. |

## Results: A100-SXM4-80GB (sm_80, #68633's emulated-FP8 path), `results/bench_NVIDIA_A100_SXM4_80GB.json`
Same kernel structure for both (one query row per program, BLOCK_N = 64); only the cache format differs.
44/44 tests pass, including the merged kernel's FP8 path being bitwise identical to #68633.

| Shape (64 heads, dim 128) | INT8 | FP8 emulated (#68633) | INT8 faster |
|---|---|---|---|
| prefill 2k x 2k causal | 0.254 ms | 0.991 ms | 3.89x |
| prefill 4k x 4k causal | 0.802 ms | 3.755 ms | 4.68x |
| prefill 8k x 8k causal | 3.19 ms | 14.77 ms | 4.62x |
| prefill 1k queries x 16k context | 1.39 ms | 6.72 ms | 4.84x |
| decode B=1, 8k | 0.013 ms | 0.018 ms | 1.44x |
| decode B=16 / 64 / 128, 8k | 0.035 / 0.104 / 0.188 ms | 0.087 / 0.292 / 0.551 ms | 2.51 / 2.80 / 2.93x |
| decode B=1 / 16 / 64, 32k | 0.019 / 0.090 / 0.353 ms | 0.032 / 0.269 / 1.077 ms | 1.70 / 3.01 / 3.05x |
| decode B=64, 32k, next_n=2 (MTP) | 0.647 ms | 2.125 ms | 3.28x |

- Prefill: INT8 reaches 135-192 TOP/s; emulated FP8 stays at 35-40 TOP/s whatever the shape, i.e. it is bound by the
  software E4M3 decode, not by the tensor cores.
- Decode: emulated FP8 tops out at ~257 GB/s of cache reads; INT8 reaches 785 GB/s. On an A100 the decode, not
  memory, is FP8's bottleneck. (On an L4, ~300 GB/s, both are memory-bound and tie: `results/bench_NVIDIA_L4_v1.json`.)
- SM75 (T4) is out of scope for the first version, per the reviewer: #68633 needs sm_80+, and Triton's int8 dot has
  no fast path on sm_75.

Next: end-to-end eval on real weights (top-2048 overlap + generation quality).

## Run
```
pip install torch triton pytest
python -m pytest -q
python bench.py
```

License: Apache-2.0 (same as vLLM).
