# SPDX-License-Identifier: Apache-2.0
"""Triton INT8 MQA logits kernels for DeepSeek Sparse Attention (DSA) on GPUs without FP8.

Drop-in INT8 counterparts of `fp8_mqa_logits_triton` (prefill) and `fp8_paged_mqa_logits_triton` (decode)
from vLLM PR #68633, with the same arguments, grid, tile sizes and paged-cache layout. Only the number
format changes:

  FP8 (emulated, sm < 8.9): load E4M3 byte -> ~15 integer ops to rebuild a float -> bf16 tl.dot -> fp32
  INT8 (this file):         load int8 byte -------------------------------------> int8 tl.dot -> int32

score[m, n] = k_scale[n] * sum_h weights[m, h] * relu(q[m, h] . k[n])

- q: int8, one scale per (token, head), already folded into `weights` (relu(s * x) = s * relu(x) for s > 0).
- k: int8, one fp32 scale per token.
- The int32 dot is exact: |q . k| <= 128 * 127 * 127 ~ 2.1M, far below 2^31.
- Paged cache page = [BLOCK_SIZE x HEAD_DIM int8 keys][BLOCK_SIZE x 4-byte fp32 scales], 132 B per token at
  HEAD_DIM = 128, byte-for-byte the same layout vLLM uses for FP8.

int8 tl.dot uses INT8 tensor cores on sm_80+ (A100, A10, L4, RTX 30/40). On sm_75 (T4, RTX 20) Triton has no
fast int8 path; those GPUs need a dp4a / mma.m8n8k16 kernel (see kernels/turing/kernels_v2.py), not this one.
"""

import torch
import triton
import triton.language as tl


def _num_sms(device_index):
    return torch.cuda.get_device_properties(device_index or 0).multi_processor_count


def _compute_mqa_splits(num_rows: int, num_tiles: int, device_index: int | None) -> int:
    """Same split heuristic as #68633: aim for 8 programs per SM."""
    if num_rows <= 0 or num_tiles <= 0:
        return 1
    target_ctas = 8 * max(1, _num_sms(device_index))
    if num_rows >= target_ctas:
        splits = triton.cdiv(num_tiles, 8)
    else:
        splits = triton.cdiv(target_ctas, num_rows)
    return max(1, min(num_tiles, splits, 65535))


# ----------------------------------------------------------------------------------------------------------
# Prefill: keys contiguous [N, D]
# ----------------------------------------------------------------------------------------------------------
@triton.jit(do_not_specialize=["max_seqlen_k", "num_keys", "num_splits"])
def _int8_mqa_logits_kernel(
    q_ptr,  # [M, H, D] int8
    k_ptr,  # [N, D] int8
    k_scale_ptr,  # [N] fp32
    weights_ptr,  # [M, H] fp32 (q scales folded in)
    cu_ks_ptr,  # [M] int32
    cu_ke_ptr,  # [M] int32
    out_ptr,  # [M, max_seqlen_k] fp32
    stride_qm: tl.int64,
    stride_qh: tl.int64,
    stride_kn: tl.int64,
    stride_ks: tl.int64,
    stride_wm: tl.int64,
    stride_wh: tl.int64,
    stride_om: tl.int64,
    max_seqlen_k,
    num_keys,
    num_splits,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)

    ks = tl.load(cu_ks_ptr + row)
    ke = tl.load(cu_ke_ptr + row)
    row_len = tl.minimum(tl.maximum(ke - ks, 0), max_seqlen_k)
    row_tiles = tl.cdiv(row_len, BLOCK_N)
    if split >= row_tiles:
        return

    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_D)
    mask_h = offs_h < NUM_HEADS
    mask_d = offs_d < HEAD_DIM

    q_offs = row * stride_qm + offs_h[:, None].to(tl.int64) * stride_qh + offs_d[None, :]
    q = tl.load(q_ptr + q_offs, mask=mask_h[:, None] & mask_d[None, :], other=0)  # int8, no decode
    w = tl.load(
        weights_ptr + row * stride_wm + offs_h.to(tl.int64) * stride_wh, mask=mask_h, other=0.0
    ).to(tl.float32)

    offs_n = tl.arange(0, BLOCK_N)
    for tile_id in range(split, row_tiles, num_splits):
        col_offs = tile_id * BLOCK_N + offs_n
        valid_col = col_offs < row_len
        k_idx = ks + col_offs
        valid_k = valid_col & (k_idx >= 0) & (k_idx < num_keys)

        k_offs = k_idx[:, None].to(tl.int64) * stride_kn + offs_d[None, :]
        k = tl.load(k_ptr + k_offs, mask=valid_k[:, None] & mask_d[None, :], other=0)  # int8
        k_scale = tl.load(k_scale_ptr + k_idx.to(tl.int64) * stride_ks, mask=valid_k, other=0.0).to(tl.float32)

        # [BLOCK_H, D] int8 @ [D, BLOCK_N] int8 -> [BLOCK_H, BLOCK_N] int32 (exact), then fp32
        dot = tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32)
        weighted = tl.sum(tl.maximum(dot, 0.0) * w[:, None], axis=0)
        scores = tl.where(valid_col, weighted * k_scale, float("-inf"))
        tl.store(out_ptr + row * stride_om + col_offs, scores, mask=col_offs < max_seqlen_k)


def int8_mqa_logits_triton(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    max_seqlen_k: int,
) -> torch.Tensor:
    """INT8 version of `fp8_mqa_logits_triton`. Same contract: row i holds scores for keys
    [cu_seqlen_ks[i], cu_seqlen_ke[i]) starting at column 0; output [M, max_seqlen_k] fp32.

    q: [M, H, D] int8 (q scales folded into `weights`). kv: (k [N, D] int8, k_scale [N] fp32).
    """
    k_quant, k_scale = kv
    assert q.dtype == torch.int8 and k_quant.dtype == torch.int8
    assert q.ndim == 3 and k_quant.ndim == 2
    num_rows, num_heads, head_dim = q.shape
    num_keys, k_head_dim = k_quant.shape
    assert head_dim == k_head_dim, f"q head_dim {head_dim} != k head_dim {k_head_dim}"
    assert k_scale.ndim == 1 and k_scale.shape[0] == num_keys
    assert weights.shape == (num_rows, num_heads)

    out = torch.empty((num_rows, max_seqlen_k), dtype=torch.float32, device=q.device)
    if num_rows == 0 or max_seqlen_k == 0:
        return out

    q = q if q.stride(-1) == 1 else q.contiguous()
    k_quant = k_quant if k_quant.stride(-1) == 1 else k_quant.contiguous()

    block_h = max(16, triton.next_power_of_2(num_heads))
    block_d = max(32, triton.next_power_of_2(head_dim))  # int8 mma needs K >= 32
    block_n = 64
    num_tiles = triton.cdiv(max_seqlen_k, block_n)
    num_splits = _compute_mqa_splits(num_rows, num_tiles, q.device.index)

    _int8_mqa_logits_kernel[(num_rows, num_splits)](
        q, k_quant, k_scale, weights, cu_seqlen_ks, cu_seqlen_ke, out,
        q.stride(0), q.stride(1), k_quant.stride(0), k_scale.stride(0),
        weights.stride(0), weights.stride(1), out.stride(0),
        max_seqlen_k, num_keys, num_splits,
        NUM_HEADS=num_heads, HEAD_DIM=head_dim, BLOCK_H=block_h, BLOCK_D=block_d, BLOCK_N=block_n,
        num_warps=4,
    )
    return out


# ----------------------------------------------------------------------------------------------------------
# Decode: keys in the paged indexer cache
# ----------------------------------------------------------------------------------------------------------
@triton.jit(do_not_specialize=["max_model_len", "max_blocks", "num_blocks", "num_splits"])
def _int8_paged_mqa_logits_kernel(
    q_ptr,  # [B * next_n, H, D] int8
    kv_u8_ptr,  # uint8 view of [num_blocks, block_size, (1,) D + 4]
    weights_ptr,  # [B * next_n, H] fp32
    ctx_lens_ptr,  # [B, next_n] or [B] int32
    block_tables_ptr,  # [B_bt, max_blocks] int32
    indices_ptr,  # optional [B * next_n] int32
    out_ptr,  # [B * next_n, max_model_len] fp32
    stride_qm: tl.int64,
    stride_qh: tl.int64,
    kv_block_stride_bytes: tl.int64,
    stride_wm: tl.int64,
    stride_wh: tl.int64,
    stride_ctx_b: tl.int64,
    stride_ctx_n: tl.int64,
    stride_bt_b: tl.int64,
    stride_bt_k: tl.int64,
    stride_om: tl.int64,
    max_model_len,
    max_blocks,
    num_blocks,
    num_splits,
    BLOCK_SIZE: tl.constexpr,
    NEXT_N: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CTX_2D: tl.constexpr,
    HAS_INDICES: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)

    b = row // NEXT_N
    n = row % NEXT_N
    if HAS_INDICES:
        req_idx = tl.load(indices_ptr + row).to(tl.int64)
        if req_idx < 0:
            return
    else:
        req_idx = b

    if CTX_2D:
        seq_len = tl.load(ctx_lens_ptr + b * stride_ctx_b + n * stride_ctx_n)
    else:
        raw_len = tl.load(ctx_lens_ptr + b * stride_ctx_b)
        seq_len = tl.maximum(raw_len - (NEXT_N - 1 - n.to(tl.int32)), 0)

    seq_len = tl.minimum(tl.maximum(seq_len, 0), max_model_len)
    row_tiles = tl.cdiv(seq_len, BLOCK_N)
    if split >= row_tiles:
        return

    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_D)
    mask_h = offs_h < NUM_HEADS
    mask_d = offs_d < HEAD_DIM

    q_offs = row * stride_qm + offs_h[:, None].to(tl.int64) * stride_qh + offs_d[None, :]
    q = tl.load(q_ptr + q_offs, mask=mask_h[:, None] & mask_d[None, :], other=0)
    w = tl.load(
        weights_ptr + row * stride_wm + offs_h.to(tl.int64) * stride_wh, mask=mask_h, other=0.0
    ).to(tl.float32)

    offs_n = tl.arange(0, BLOCK_N)
    bt_row_ptr = block_tables_ptr + req_idx * stride_bt_b
    scale_section_bytes: tl.constexpr = BLOCK_SIZE * HEAD_DIM
    k_i8_ptr = kv_u8_ptr.to(tl.pointer_type(tl.int8))

    for tile_id in range(split, row_tiles, num_splits):
        pos = tile_id * BLOCK_N + offs_n
        valid_pos = pos < seq_len
        logical_block = pos // BLOCK_SIZE
        offset_in_block = pos % BLOCK_SIZE
        valid_blk = valid_pos & (logical_block < max_blocks)

        phys_block = tl.load(bt_row_ptr + logical_block.to(tl.int64) * stride_bt_k, mask=valid_blk, other=-1)
        valid_k = valid_blk & (phys_block >= 0) & (phys_block < num_blocks)
        block_base = phys_block.to(tl.int64) * kv_block_stride_bytes

        # Page layout: [0, BLOCK_SIZE * HEAD_DIM) int8 keys, then BLOCK_SIZE fp32 scales.
        k_byte_offs = block_base[:, None] + offset_in_block[:, None].to(tl.int64) * HEAD_DIM + offs_d[None, :]
        k = tl.load(k_i8_ptr + k_byte_offs, mask=valid_k[:, None] & mask_d[None, :], other=0)

        scale_byte_offs = block_base + scale_section_bytes + offset_in_block.to(tl.int64) * 4
        k_scale = tl.load((kv_u8_ptr + scale_byte_offs).to(tl.pointer_type(tl.float32)), mask=valid_k, other=0.0)

        dot = tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32)
        weighted = tl.sum(tl.maximum(dot, 0.0) * w[:, None], axis=0)
        scores = tl.where(valid_pos, weighted * k_scale, float("-inf"))
        tl.store(out_ptr + row * stride_om + pos, scores, mask=pos < max_model_len)


def int8_paged_mqa_logits_triton(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
    indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """INT8 version of `fp8_paged_mqa_logits_triton`. Output [B * next_n, max_model_len] fp32.

    q: [B, next_n, H, D] int8. kv_cache: [num_blocks, block_size, 1, D + 4] (or 3D) uint8, pages laid out as
    [block_size x D int8 keys][block_size x fp32 scales]. context_lens: [B, next_n] or [B] int32.
    """
    assert q.ndim == 4 and q.dtype == torch.int8, f"Expected 4D int8 q, got {q.shape} {q.dtype}"
    batch_size, next_n, num_heads, head_dim = q.shape
    num_rows = batch_size * next_n

    if kv_cache.ndim == 4:
        assert kv_cache.shape[2] == 1
        num_blocks, block_size, _, row_bytes = kv_cache.shape
    elif kv_cache.ndim == 3:
        num_blocks, block_size, row_bytes = kv_cache.shape
    else:
        raise ValueError(f"Expected 3D or 4D kv_cache, got shape {kv_cache.shape}")
    assert kv_cache.dtype == torch.uint8
    assert row_bytes >= head_dim + 4
    kv_block_stride_bytes = int(kv_cache.stride(0))
    assert kv_block_stride_bytes % 4 == 0 and (block_size * head_dim) % 4 == 0

    assert weights.shape == (num_rows, num_heads)
    assert block_tables.ndim == 2
    max_blocks = block_tables.shape[1]

    if context_lens.ndim == 2:
        assert context_lens.shape == (batch_size, next_n)
        ctx_2d, stride_ctx_b, stride_ctx_n = True, context_lens.stride(0), context_lens.stride(1)
    elif context_lens.ndim == 1:
        assert context_lens.shape[0] == batch_size
        ctx_2d, stride_ctx_b, stride_ctx_n = False, context_lens.stride(0), 0
    else:
        raise ValueError(f"Expected 1D or 2D context_lens, got {context_lens.ndim}D")

    out = torch.empty((num_rows, max_model_len), dtype=torch.float32, device=q.device)
    if num_rows == 0 or max_model_len == 0:
        return out

    q_flat = q.reshape(num_rows, num_heads, head_dim)
    if q_flat.stride(-1) != 1:
        q_flat = q_flat.contiguous()

    block_h = max(16, triton.next_power_of_2(num_heads))
    block_d = max(32, triton.next_power_of_2(head_dim))
    block_n = 64
    num_tiles = triton.cdiv(max_model_len, block_n)
    num_splits = _compute_mqa_splits(num_rows, num_tiles, q.device.index)

    _int8_paged_mqa_logits_kernel[(num_rows, num_splits)](
        q_flat, kv_cache, weights, context_lens, block_tables,
        indices if indices is not None else context_lens, out,
        q_flat.stride(0), q_flat.stride(1), kv_block_stride_bytes,
        weights.stride(0), weights.stride(1), stride_ctx_b, stride_ctx_n,
        block_tables.stride(0), block_tables.stride(1), out.stride(0),
        max_model_len, max_blocks, num_blocks, num_splits,
        BLOCK_SIZE=block_size, NEXT_N=next_n, NUM_HEADS=num_heads, HEAD_DIM=head_dim,
        BLOCK_H=block_h, BLOCK_D=block_d, BLOCK_N=block_n,
        CTX_2D=ctx_2d, HAS_INDICES=indices is not None,
        num_warps=4,
    )
    return out
