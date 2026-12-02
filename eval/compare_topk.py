"""Top-k agreement between two e2e_topk.py runs: python compare_topk.py topk_fp8.pt topk_int8.pt"""
import sys

import torch

A, B = torch.load(sys.argv[1]), torch.load(sys.argv[2]); K = A["topk"]
print(f"{A['kv_dtype']} vs {B['kv_dtype']}, top-{K}: fraction of selected tokens that differ")
allv = []
for ra, rb in zip(A["results"], B["results"]):
    for name in sorted(ra["layers"]):
        qa, ia = ra["layers"][name]; qb, ib = rb["layers"][name]; assert torch.equal(qa, qb)
        diff = []
        for x, y in zip(ia.tolist(), ib.tolist()):
            sx = {t for t in x if t >= 0}; sy = {t for t in y if t >= 0}
            diff.append(1 - len(sx & sy) / max(len(sx), 1))
        d = torch.tensor(diff); allv.append(d)
        print(f"  L={ra['L']:6d} w={ra['window']} {name}: mean {100 * d.mean():.2f}%  max {100 * d.max():.2f}%")
print(f"overall mean {100 * torch.cat(allv).mean():.2f}%")
