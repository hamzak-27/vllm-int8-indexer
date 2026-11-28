# SPDX-License-Identifier: Apache-2.0
"""Correctness: INT8 kernels (and the vendored FP8 baseline) vs a float64 reference on the same stored values.

INT8: the int32 dot is exact, so the only error is fp32 rounding in relu * w * scale -> tight tolerance.
FP8: E4M3 -> bf16 is exact, dot accumulates in fp32 -> also tight.
"""

import pytest
import torch

from fp8_mqa_logits_pr68633 import fp8_mqa_logits_triton, fp8_paged_mqa_logits_triton
from int8_mqa_logits import int8_mqa_logits_triton, int8_paged_mqa_logits_triton
from mqa_logits_triton import fp8_mqa_logits_triton as unified_prefill
from mqa_logits_triton import fp8_paged_mqa_logits_triton as unified_paged
from quant import build_paged_cache, logits_ref, quant_k_fp8, quant_k_int8, quant_q_fp8, quant_q_int8

H, D = 64, 128  # DeepSeek-V3.2 indexer: 64 heads, head dim 128
DEV = "cuda"

FORMATS = {
    "int8": (quant_q_int8, quant_k_int8, int8_mqa_logits_triton, int8_paged_mqa_logits_triton),
    "fp8": (quant_q_fp8, quant_k_fp8, fp8_mqa_logits_triton, fp8_paged_mqa_logits_triton),
    # #68633's kernels with the INT8 cache option (the shape of the eventual PR)
    "unified_int8": (quant_q_int8, quant_k_int8, unified_prefill, unified_paged),
    "unified_fp8": (quant_q_fp8, quant_k_fp8, unified_prefill, unified_paged),
}
# #68633's kernels use a bf16 tl.dot, which Triton can't compile below sm_80 (no bf16 mma on Turing).
NO_BF16_DOT = torch.cuda.get_device_capability() < (8, 0)


@pytest.fixture(autouse=True)
def _skip_fp8_below_sm80(request):
    fmt = request.node.callspec.params.get("fmt") if hasattr(request.node, "callspec") else None
    needs_fp8 = fmt in ("fp8", "unified_fp8") or request.node.name == "test_int8_more_accurate_than_fp8_on_gaussian"
    if needs_fp8 and NO_BF16_DOT:
        pytest.skip("FP8 baseline (#68633) needs sm_80+: bf16 tl.dot")


def _close(out, ref, mask):
    o, r = out[mask].double(), ref[mask]
    err = ((o - r).abs() / (r.abs().max() + 1e-30)).max().item()
    assert err < 1e-5, f"max error relative to max|ref| = {err:.2e}"


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("M,N,start", [(1, 64, 63), (37, 300, 263), (256, 1024, 768), (128, 128, 0)])
def test_prefill(fmt, M, N, start):
    qq, qk, kern, _ = FORMATS[fmt]
    torch.manual_seed(M + N)
    q = torch.randn(M, H, D, device=DEV)
    k = torch.randn(N, D, device=DEV)
    w = torch.randn(M, H, device=DEV)
    q8, w8 = qq(q, w)
    k8, ks = qk(k)
    # causal rows: query i sees keys [0, start + i + 1)
    cu_ks = torch.zeros(M, dtype=torch.int32, device=DEV)
    cu_ke = (start + torch.arange(M, device=DEV) + 1).clamp(max=N).to(torch.int32)
    out = kern(q8, (k8, ks), w8, cu_ks, cu_ke, N)
    ref = logits_ref(q8, w8, k8, ks)
    mask = torch.arange(N, device=DEV)[None, :] < (cu_ke - cu_ks)[:, None]
    _close(out, ref, mask)
    # columns inside the last tile but past the row's end are -inf (part of the contract)
    tail = (~mask) & (torch.arange(N, device=DEV)[None, :] < ((cu_ke - cu_ks + 63) // 64 * 64)[:, None])
    assert torch.isneginf(out[tail]).all()


@pytest.mark.parametrize("fmt", FORMATS)
def test_prefill_offset_windows(fmt):
    """Rows whose key windows start past 0 (cu_seqlen_ks > 0), as in chunked prefill over several requests."""
    qq, qk, kern, _ = FORMATS[fmt]
    torch.manual_seed(1)
    M, N = 50, 500
    q8, w8 = qq(torch.randn(M, H, D, device=DEV), torch.randn(M, H, device=DEV))
    k8, ks = qk(torch.randn(N, D, device=DEV))
    cu_ks = torch.randint(0, 200, (M,), device=DEV, dtype=torch.int32)
    cu_ke = (cu_ks + torch.randint(1, 300, (M,), device=DEV, dtype=torch.int32)).clamp(max=N)
    maxlen = int((cu_ke - cu_ks).max())
    out = kern(q8, (k8, ks), w8, cu_ks, cu_ke, maxlen)
    ref = logits_ref(q8, w8, k8, ks)
    for i in range(M):
        a, b = int(cu_ks[i]), int(cu_ke[i])
        _close(out[i, :b - a], ref[i, a:b], torch.ones(b - a, dtype=torch.bool, device=DEV))


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("next_n,ctx_2d", [(1, True), (1, False), (2, True), (2, False)])
@pytest.mark.parametrize("block_size", [64])
def test_paged_decode(fmt, next_n, ctx_2d, block_size):
    qq, qk, _, kern = FORMATS[fmt]
    torch.manual_seed(next_n * 10 + ctx_2d)
    lens = [1, 63, 64, 65, 500, 1100]
    B, max_len = len(lens), 1280
    k_list, s_list = zip(*[qk(torch.randn(L, D, device=DEV)) for L in lens])
    cache, tables = build_paged_cache(list(k_list), list(s_list), block_size)
    q8, w8 = qq(torch.randn(B, next_n, H, D, device=DEV), torch.randn(B * next_n, H, device=DEV))
    L = torch.tensor(lens, dtype=torch.int32, device=DEV)
    # row (b, j) sees L_b - (next_n - 1 - j) keys, both for 1D and 2D context_lens
    eff = torch.stack([(L - (next_n - 1 - j)).clamp(min=0) for j in range(next_n)], 1)
    ctx = eff.contiguous() if ctx_2d else L
    out = kern(q8, cache, w8, ctx, tables, max_len)
    qf = q8.reshape(B * next_n, H, D)
    for b in range(B):
        ref = logits_ref(qf[b * next_n:(b + 1) * next_n], w8[b * next_n:(b + 1) * next_n], k_list[b], s_list[b])
        for j in range(next_n):
            n = int(eff[b, j])
            if n == 0:
                continue
            _close(out[b * next_n + j, :n], ref[j, :n], torch.ones(n, dtype=torch.bool, device=DEV))


@pytest.mark.parametrize("fmt", FORMATS)
def test_paged_matches_prefill(fmt):
    """Same keys stored contiguously vs paged -> identical scores (bitwise)."""
    qq, qk, pre, paged = FORMATS[fmt]
    torch.manual_seed(7)
    N = 777
    k8, ks = qk(torch.randn(N, D, device=DEV))
    q8, w8 = qq(torch.randn(1, 1, H, D, device=DEV), torch.randn(1, H, device=DEV))
    cache, tables = build_paged_cache([k8], [ks], 64)
    a = paged(q8, cache, w8, torch.tensor([[N]], dtype=torch.int32, device=DEV), tables, N)
    b = pre(q8[0], (k8, ks), w8,
            torch.zeros(1, dtype=torch.int32, device=DEV), torch.full((1,), N, dtype=torch.int32, device=DEV), N)
    assert torch.equal(a, b)


def test_int8_more_accurate_than_fp8_on_gaussian():
    """Sanity check of the formats themselves vs the unquantized float scores (not a kernel test)."""
    torch.manual_seed(0)
    M, N = 64, 2048
    q, k, w = torch.randn(M, H, D, device=DEV), torch.randn(N, D, device=DEV), torch.rand(M, H, device=DEV)
    exact = logits_ref(q, w, k, torch.ones(N, device=DEV))
    errs = {}
    for fmt, (qq, qk, kern, _) in FORMATS.items():
        q8, w8 = qq(q, w)
        k8, ks = qk(k)
        out = kern(q8, (k8, ks), w8, torch.zeros(M, dtype=torch.int32, device=DEV),
                   torch.full((M,), N, dtype=torch.int32, device=DEV), N)
        errs[fmt] = ((out.double() - exact).norm() / exact.norm()).item()
    assert errs["int8"] < errs["fp8"], errs


@pytest.mark.parametrize("fp8", [False, True])
def test_unified_matches_standalone(fp8):
    """The merged kernel gives bitwise the same output as our INT8 kernel and as #68633's FP8 kernel."""
    if fp8 and NO_BF16_DOT:
        pytest.skip("needs sm_80+")
    qq, qk, pre, paged = FORMATS["fp8" if fp8 else "int8"]
    torch.manual_seed(3)
    B, L = 4, 640
    k8, ks = qk(torch.randn(B * L, D, device=DEV))
    q8, w8 = qq(torch.randn(B, 2, H, D, device=DEV), torch.randn(B * 2, H, device=DEV))
    cache, tables = build_paged_cache(list(k8.view(B, L, D)), list(ks.view(B, L)), 64)
    ctx = torch.full((B,), L, dtype=torch.int32, device=DEV)
    # only compare written columns: outputs are torch.empty and tiles past a row's length are skipped
    cols = torch.arange(B * L, device=DEV)[None, :]
    assert torch.equal(paged(q8, cache, w8, ctx, tables, L), unified_paged(q8, cache, w8, ctx, tables, L))
    qf, wf = q8.reshape(B * 2, H, D), w8
    ks0 = torch.zeros(B * 2, dtype=torch.int32, device=DEV)
    ke = torch.randint(1, B * L, (B * 2,), dtype=torch.int32, device=DEV)
    m = cols < ((ke + 63) // 64 * 64)[:, None]
    a, b = pre(qf, (k8, ks), wf, ks0, ke, B * L), unified_prefill(qf, (k8, ks), wf, ks0, ke, B * L)
    assert torch.equal(a[m], b[m])
