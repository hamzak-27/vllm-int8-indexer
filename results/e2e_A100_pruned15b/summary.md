# End-to-end run: vLLM branch `int8-indexer-cache` on A100-SXM4-80GB (2026-12-02)

- Branch: hamzak-27/vllm `int8-indexer-cache` @ f9d053449 + fix (dsa_indexer_uses_fp4 / metadata builder accept int8 for V3.2),
  on top of PR #68633 (3470b0db1). vLLM 0.34.0rc1.dev965 precompiled, torch 2.14.0+cu132. Runpod Secure, US-MD-1.
- Model: ubicloud/DeepSeek-V3.2-Pruned-15B (real DeepSeek-V3.2 layers 0-3, FP8 weights, index_topk 2048, 64 index heads).
  Truncated to 4 layers, so its text output is meaningless (ppl ~1e6); it exercises the real indexer path on real weights.
- Text: Salesforce/wikitext wikitext-103-raw-v1 test, disjoint windows.

## Tests
`pytest tests/v1/attention/test_int8_indexer_cache.py tests/v1/attention/test_triton_mla_sparse.py tests/kernels/test_fused_deepseek_v32_norm_rope.py tests/v1/attention/test_sparse_mla_kv_cache_layout.py`
-> `113 passed, 224 skipped, 17 warnings in 11.48s` (skips: native FP8 SM89+ / SM100 only).

## Bug found by the engine run (fixed)
`indexer_kv_dtype='int8'` failed at engine start: the shared DeepseekV32IndexerMetadataBuilder calls
`dsa_indexer_uses_fp4()`, which rejected int8. Now it returns False for int8 on the V3.2-style archs (still raises for V4),
and the builder excludes int8 from fused_mqa_topk chunk planning (int8 keeps the dense-logits path).

## Engine: output log-probs, fp8 (reference) vs int8 (eval/e2e_logprobs.py, eval/compare.py), positions >= 2048
| prompt len | positions | top-1 agree | KL mean | KL p99 | greedy 32-token gen identical |
|---|---|---|---|---|---|
| 4,096 (x4) | 8,192 | 98.78% | 3.1e-4 | 2.3e-2 | 4/4 |
| 8,192 (x4) | 24,576 | 98.42% | 5.3e-4 | 2.5e-2 | 3/4 |
| 16,384 (x4) | 57,344 | 98.21% | 6.9e-4 | 2.6e-2 | 3/4 |
Wall time, 12 prompts incl. 32-token generation: fp8 24.5 s, int8 23.3 s.

## Engine: top-2048 selection, fp8 vs int8 (eval/e2e_topk.py, eval/compare_topk.py)
256 query rows per prompt per layer, 2 x 8k + 2 x 16k prompts. Fraction of selected tokens that differ:
layer 0: 0.51-0.69% | layer 1: 1.60-2.69% | layer 2: 1.45-1.63% | layer 3: 1.03-1.22% | overall mean 1.36%.
Consistent with the offline exact-reference study on the same layers (results/ds_layers.json in deepseek-v32-gtx1650):
FP8 ue8m0 loses 0.59-1.71% of the exact top-2048, INT8 0.20-0.62%, so their mutual difference should be ~1-2%.

## Not done here
A dense reference (hf_overrides index_topk=16384) fails: triton_convert_req_index_to_global_index rejects the launch
(CUDA invalid argument), so the exact reference stays the offline study. Generation quality on a full model is pending
(biondogs / 8 x A100 QuantTrio AWQ).
