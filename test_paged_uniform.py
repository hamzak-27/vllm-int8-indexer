# SPDX-License-Identifier: Apache-2.0
import torch

from int8_mqa_logits import int8_paged_mqa_logits_triton
from quant import build_paged_cache, build_paged_cache_uniform, quant_k_int8, quant_q_int8


def test_uniform_builder_matches_loop_builder():
    torch.manual_seed(0)
    B, L, H, D = 3, 256, 64, 128
    k8, ks = quant_k_int8(torch.randn(B, L, D, device="cuda"))
    q8, w8 = quant_q_int8(torch.randn(B, 1, H, D, device="cuda"), torch.randn(B, H, device="cuda"))
    ctx = torch.full((B, 1), L, dtype=torch.int32, device="cuda")
    c1, t1 = build_paged_cache_uniform(k8, ks)
    c2, t2 = build_paged_cache(list(k8), list(ks), extra_blocks=0)
    assert torch.equal(int8_paged_mqa_logits_triton(q8, c1, w8, ctx, t1, L),
                       int8_paged_mqa_logits_triton(q8, c2, w8, ctx, t2, L))
