# SPDX-License-Identifier: Apache-2.0
"""Time INT8 vs #68633's FP8 (emulated below sm_89) MQA-logits kernels on DeepSeek-V3.2 indexer shapes.

Both kernels have the same grid, tile sizes (BLOCK_N = 64, one query row per program) and paged layout, so
the difference is the number format: software E4M3 decode + bf16 tensor cores vs int8 tensor cores.

  python bench.py                 # all shapes, writes results/bench_<gpu>.json
  python bench.py --quick         # a few shapes
"""

import argparse
import json
import os
import re

import torch
import triton

from fp8_mqa_logits_pr68633 import fp8_mqa_logits_triton, fp8_paged_mqa_logits_triton
from mqa_logits_triton import fp8_mqa_logits_triton as unified_prefill
from mqa_logits_triton import fp8_paged_mqa_logits_triton as unified_paged
from quant import build_paged_cache_uniform, quant_k_fp8, quant_k_int8, quant_q_fp8, quant_q_int8

H, D, BS = 64, 128, 64
DEV = "cuda"

def _emulated(kern):
    """#68633's kernel with the software E4M3 decode forced on (what A100 / A10 run), for sm_89+ GPUs."""
    def run(*a, **k):
        os.environ["MQA_FORCE_EMULATE_FP8"] = "1"
        try:
            return kern(*a, **k)
        finally:
            os.environ.pop("MQA_FORCE_EMULATE_FP8")
    return run


FMT = {
    # INT8 = #68633's kernel with the INT8 cache option (mqa_logits_triton.py)
    "int8": (quant_q_int8, quant_k_int8, unified_prefill, unified_paged),
    # FP8 = #68633 unchanged: emulated below sm_89, native fp8 loads on sm_89+
    "fp8": (quant_q_fp8, quant_k_fp8, fp8_mqa_logits_triton, fp8_paged_mqa_logits_triton),
    "fp8_emul": (quant_q_fp8, quant_k_fp8, _emulated(fp8_mqa_logits_triton), _emulated(fp8_paged_mqa_logits_triton)),
}


def timed(fn):
    return triton.testing.do_bench(fn, warmup=25, rep=200, return_mode="median")


def bench_prefill(fmt, M, N):
    """Causal chunk: M queries are the last M positions of an N-token context (M == N is a full prefill)."""
    qq, qk, kern, _ = FMT[fmt]
    torch.manual_seed(0)
    q8, w8 = qq(torch.randn(M, H, D, device=DEV), torch.rand(M, H, device=DEV))
    k8, ks = qk(torch.randn(N, D, device=DEV))
    cu_ks = torch.zeros(M, dtype=torch.int32, device=DEV)
    cu_ke = (N - M + 1 + torch.arange(M, device=DEV)).to(torch.int32)
    ms = timed(lambda: kern(q8, (k8, ks), w8, cu_ks, cu_ke, N))
    pairs = int((cu_ke - cu_ks).sum())
    return {"ms": ms, "tops": 2 * H * D * pairs / ms / 1e9}


def bench_decode(fmt, B, ctx, next_n=1):
    qq, qk, _, kern = FMT[fmt]
    torch.manual_seed(0)
    k8, ks = qk(torch.randn(B, ctx, D, device=DEV))
    cache, tables = build_paged_cache_uniform(k8, ks, BS)
    del k8, ks
    q8, w8 = qq(torch.randn(B, next_n, H, D, device=DEV), torch.rand(B * next_n, H, device=DEV))
    lens = torch.full((B, next_n), ctx, dtype=torch.int32, device=DEV)
    ms = timed(lambda: kern(q8, cache, w8, lens, tables, ctx))
    cache_bytes = B * ctx * (D + 4)
    return {"ms": ms, "cache_gbps": cache_bytes / ms / 1e6, "tops": 2 * H * D * B * next_n * ctx / ms / 1e9}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    cap = torch.cuda.get_device_capability()
    gpu = torch.cuda.get_device_name()
    fmts = ["int8"]
    if cap >= (8, 0):  # #68633 needs bf16 tl.dot -> sm_80+
        fmts.append("fp8")  # emulated on sm_80 / sm_86, native on sm_89+
    if cap >= (8, 9):
        fmts.append("fp8_emul")
    print(f"{gpu} sm_{cap[0]}{cap[1]}  triton {triton.__version__}  torch {torch.__version__}  formats {fmts}")

    prefill = [(2048, 2048), (4096, 4096), (8192, 8192), (1024, 16384)]
    decode = [(1, 8192, 1), (16, 8192, 1), (64, 8192, 1), (128, 8192, 1),
              (1, 32768, 1), (16, 32768, 1), (64, 32768, 1), (64, 32768, 2)]
    if args.quick:
        prefill, decode = prefill[:2], [decode[0], decode[2], decode[6]]

    rows = []

    def run(kind, shape, fn):
        r = {"kind": kind, "shape": shape}
        for f in fmts:
            try:
                r[f] = fn(f)
            except torch.cuda.OutOfMemoryError:
                r[f] = None
            torch.cuda.empty_cache()
        sp = "".join(f"  {f}/int8 {r[f]['ms'] / r['int8']['ms']:.2f}x" for f in fmts[1:] if r[f] and r["int8"])
        cols = "  ".join(f"{f} {r[f]['ms']:8.3f} ms" if r[f] else f"{f}  OOM" for f in fmts)
        print(f"{kind:7s} {str(shape):22s} {cols}{sp}")
        rows.append(r)

    for M, N in prefill:
        run("prefill", {"M": M, "N": N}, lambda f: bench_prefill(f, M, N))
    for B, ctx, nn in decode:
        run("decode", {"B": B, "ctx": ctx, "next_n": nn}, lambda f: bench_decode(f, B, ctx, nn))

    os.makedirs(args.out, exist_ok=True)
    tag = re.sub(r"[^A-Za-z0-9]+", "_", gpu).strip("_")
    path = os.path.join(args.out, f"bench_{tag}.json")
    meta = {"fp8_path": "native" if cap >= (8, 9) else "emulated", "gpu": gpu, "capability": list(cap), "triton": triton.__version__, "torch": torch.__version__}
    with open(path, "w") as fh:
        json.dump({"meta": meta, "rows": rows}, fh, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
