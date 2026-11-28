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

## Status
- All tests pass on a GTX 1650 (sm_75, INT8 only: #68633's bf16 `tl.dot` needs sm_80+). SM75 is out of scope
  for the first version, per the reviewer.
- **L4 (sm_89), first run** (`results/bench_NVIDIA_L4_v1.json`, standalone INT8 kernel vs #68633 with *native*
  FP8 loads): prefill INT8 1.35-1.52x faster; decode with 1 query per request tied (1.00-1.03x, both
  memory-bound at ~220 GB/s); decode with next_n = 2: 1.23x.
- Next: A100 (emulated FP8, the real target) and L4 with `fp8_emul` (forced emulation); end-to-end eval on
  real weights.

## Run
```
pip install torch triton pytest
python -m pytest -q
python bench.py
```

License: Apache-2.0 (same as vLLM).
