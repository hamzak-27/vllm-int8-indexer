# SPDX-License-Identifier: Apache-2.0
"""Quantize helpers, paged-cache builder and float64 reference, shared by the INT8 and FP8 paths.

Plain PyTorch on purpose: these are for tests and benchmarks. In vLLM the same work is done by fused Triton
kernels (`_fused_indexer_q_rope_quant_kernel` for q, the indexer K-cache insert for k); an INT8 PR changes the
quantize step inside them (round(x / s) with s = amax / 127 instead of an E4M3 encode).
"""

import torch

FP8_MAX = 448.0


# ---------------- INT8: symmetric, scale = amax / 127, fp32 scale ----------------------------------------
def _int8(x):
    x = x.float()
    s = x.abs().amax(-1).clamp_min(1e-10) / 127.0
    y = torch.round(x / s.unsqueeze(-1)).clamp_(-127, 127).to(torch.int8)
    return y, s


def quant_q_int8(q, weights):
    """q [..., H, D] float -> int8 q, and weights [M, H] with the per-(token, head) scale folded in."""
    qi, s = _int8(q)
    return qi, weights.float() * s.reshape(weights.shape)


def quant_k_int8(k):
    """k [N, D] float -> int8 [N, D], fp32 scale [N]."""
    return _int8(k)


# ---------------- FP8 E4M3 with power-of-two (ue8m0) scales, as vLLM's V3.2 indexer does ----------------
def _fp8(x):
    x = x.float()
    s = x.abs().amax(-1).clamp_min(1e-10) / FP8_MAX
    s = torch.exp2(torch.ceil(torch.log2(s)))  # ue8m0: round the scale up to a power of two
    y = (x / s.unsqueeze(-1)).clamp_(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return y, s


def quant_q_fp8(q, weights):
    qf, s = _fp8(q)
    return qf, weights.float() * s.reshape(weights.shape)


def quant_k_fp8(k):
    return _fp8(k)


# ---------------- paged indexer K-cache ------------------------------------------------------------------
def build_paged_cache(k_list, scale_list, block_size=64, extra_blocks=3, seed=0):
    """Pack per-request keys into vLLM's indexer page layout.

    k_list[b]: [L_b, D] int8 or float8_e4m3fn; scale_list[b]: [L_b] fp32.
    Page = [block_size x D key bytes][block_size x 4-byte fp32 scales]; cache shape
    [num_blocks, block_size, 1, D + 4] uint8. Physical blocks are shuffled so the block table matters.
    Returns (kv_cache, block_tables [B, max_blocks] int32).
    """
    D = k_list[0].shape[1]
    dev = k_list[0].device
    nblk = [-(-k.shape[0] // block_size) for k in k_list]
    total = sum(nblk) + extra_blocks
    max_blocks = max(nblk)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(total, generator=g).to(dev)
    cache = torch.zeros(total, block_size, 1, D + 4, dtype=torch.uint8, device=dev)
    page = cache.view(total, -1)
    tables = torch.zeros(len(k_list), max_blocks, dtype=torch.int32, device=dev)
    nxt = 0
    for b, (k, s) in enumerate(zip(k_list, scale_list)):
        kb = k.contiguous().view(torch.uint8)
        sb = s.float().contiguous().view(torch.uint8).view(-1, 4)
        for j in range(nblk[b]):
            p = int(perm[nxt]); nxt += 1
            tables[b, j] = p
            rows = kb[j * block_size:(j + 1) * block_size]
            n = rows.shape[0]
            page[p, :n * D] = rows.reshape(-1)
            page[p, block_size * D:block_size * D + n * 4] = sb[j * block_size:j * block_size + n].reshape(-1)
    return cache, tables


# ---------------- float64 reference on the stored values -------------------------------------------------
def logits_ref(q, weights, k, k_scale):
    """q [M, H, D] (int8 or fp8 stored values), weights [M, H] (q scale folded), k [N, D], k_scale [N].
    Returns [M, N] float64: k_scale[n] * sum_h w[m, h] * relu(q[m, h] . k[n])."""
    dot = torch.einsum("mhd,nd->mhn", q.double(), k.double()).clamp_min_(0)
    return (dot * weights.double().unsqueeze(-1)).sum(1) * k_scale.double().unsqueeze(0)


def build_paged_cache_uniform(k, k_scale, block_size=64, seed=0):
    """Vectorized builder for benchmarks: k [B, L, D] (int8 or fp8), k_scale [B, L] fp32, L % block_size == 0.
    Same page layout as build_paged_cache; physical blocks shuffled."""
    B, L, D = k.shape
    assert L % block_size == 0
    nb = L // block_size
    kb = k.contiguous().view(torch.uint8).reshape(B * nb, block_size * D)
    sb = k_scale.float().contiguous().view(torch.uint8).reshape(B * nb, block_size * 4)
    pages = torch.cat([kb, sb], 1)
    perm = torch.randperm(B * nb, generator=torch.Generator().manual_seed(seed)).to(k.device)
    cache = torch.empty_like(pages)
    cache[perm] = pages  # logical block i lives at physical block perm[i]
    tables = perm.view(B, nb).to(torch.int32)
    return cache.view(B * nb, block_size, 1, D + 4), tables
