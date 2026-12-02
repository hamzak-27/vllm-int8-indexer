"""Compare e2e_logprobs.py runs: python compare.py ref.pt fp8.pt int8.pt [--json out.json]
The first file is the reference (a dense run, or fp8 if no dense run exists)."""
import argparse, json
from collections import defaultdict

import torch

p = argparse.ArgumentParser(); p.add_argument("files", nargs="+"); p.add_argument("--json"); a = p.parse_args()
runs = [torch.load(f) for f in a.files]; ref = runs[0]


def kl_top(ref_ids, ref_lp, ids, lp):
    """KL(ref || run) over the ref's top-K tokens; a token missing from the run's top-K gets the run's K-th
    log-prob (an upper bound on its true log-prob, so this under-estimates KL only for those tokens)."""
    out = torch.empty(len(ref_ids))
    for i in range(len(ref_ids)):
        m = dict(zip(ids[i].tolist(), lp[i].tolist())); floor = lp[i, -1].item()
        pr = ref_lp[i].exp()
        q = torch.tensor([m.get(t, floor) for t in ref_ids[i].tolist()])
        out[i] = (pr * (ref_lp[i] - q)).sum() / pr.sum()
    return out


res = {"files": a.files, "gpu": ref["gpu"], "rows": []}
print(f"reference: {a.files[0]} ({ref['kv_dtype']}, overrides={ref['hf_overrides']})")
for run, f in zip(runs, a.files):
    by_L = defaultdict(lambda: defaultdict(list))
    for r0, r in zip(ref["rows"], run["rows"]):
        assert (r0["L"], r0["window"]) == (r["L"], r["window"])
        d = by_L[r["L"]]
        d["nll"].append(-r["true_lp"]); d["nll_ref"].append(-r0["true_lp"])
        d["top1"].append((r["top_ids"][:, 0] == r0["top_ids"][:, 0]).float())
        d["kl"].append(kl_top(r0["top_ids"], r0["top_lp"], r["top_ids"], r["top_lp"]))
        g0, g = r0["gen"], r["gen"]; n = next((i for i, (x, y) in enumerate(zip(g0, g)) if x != y), min(len(g0), len(g)))
        d["gen_match"].append(torch.tensor([float(n == len(g0))]))
    for L, d in sorted(by_L.items()):
        c = {k: torch.cat(v) for k, v in d.items()}
        row = dict(file=f, kv_dtype=run["kv_dtype"], L=L, positions=len(c["nll"]), ppl=c["nll"].mean().exp().item(),
                   ppl_ref=c["nll_ref"].mean().exp().item(), top1_agree=c["top1"].mean().item(),
                   kl_mean=c["kl"].mean().item(), kl_p99=c["kl"].quantile(0.99).item(),
                   greedy_gen_identical=c["gen_match"].mean().item(), elapsed_s=run["elapsed_s"])
        res["rows"].append(row)
        print(f"{run['kv_dtype']:>5} L={L:6d}  ppl {row['ppl']:8.3f} (ref {row['ppl_ref']:8.3f})  top-1 agree "
              f"{100 * row['top1_agree']:6.2f}%  KL mean {row['kl_mean']:.2e} p99 {row['kl_p99']:.2e}  "
              f"greedy gen identical {100 * row['greedy_gen_identical']:.0f}%")
if a.json:
    json.dump(res, open(a.json, "w"), indent=1)
