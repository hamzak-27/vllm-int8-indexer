"""End-to-end check of the indexer K-cache dtype through the real vLLM engine.

Runs one engine per invocation (one cache dtype) on long real-text prompts and saves, for every prompt
position past the first `index_topk` tokens (where the indexer actually drops tokens), the log-prob of the
true next token and the top-K prompt log-probs. compare.py then contrasts fp8 vs int8 (vs a dense
reference, if one was run).

  python e2e_logprobs.py --model /workspace/ds15b --kv-dtype fp8  --out fp8.pt
  python e2e_logprobs.py --model /workspace/ds15b --kv-dtype int8 --out int8.pt
"""
import argparse, json, time

import torch

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--kv-dtype", required=True, help="fp8 | int8 (attention_config.indexer_kv_dtype)")
p.add_argument("--lens", default="4096,8192,16384")
p.add_argument("--windows", type=int, default=4, help="prompts per length")
p.add_argument("--topk-logprobs", type=int, default=20)
p.add_argument("--hf-overrides", default=None, help='JSON, e.g. {"index_topk": 32768} for a dense reference')
p.add_argument("--gen", type=int, default=32, help="greedy tokens generated after each prompt")
p.add_argument("--start", type=int, default=2048, help="score positions >= this (the model's index_topk)")
p.add_argument("--out", required=True)
a = p.parse_args()

from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

lens = [int(x) for x in a.lens.split(",")]
tok = AutoTokenizer.from_pretrained(a.model)
text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")["text"])
ids = tok(text, add_special_tokens=False)["input_ids"]
prompts = []  # (len, window, token ids); windows are disjoint slices of the same text, same for every run
off = 0
for L in lens:
    for w in range(a.windows):
        prompts.append((L, w, ids[off:off + L])); off += L
assert off <= len(ids), f"need {off} tokens of text, have {len(ids)}"

kw = dict(model=a.model, attention_config={"indexer_kv_dtype": a.kv_dtype}, max_model_len=max(lens) + a.gen + 16,
          gpu_memory_utilization=0.85, max_num_seqs=8, trust_remote_code=True)
if a.hf_overrides:
    kw["hf_overrides"] = json.loads(a.hf_overrides)
llm = LLM(**kw)
sp = SamplingParams(max_tokens=a.gen, temperature=0.0, prompt_logprobs=a.topk_logprobs)

rows = []
t0 = time.perf_counter()
outs = llm.generate([TokensPrompt(prompt_token_ids=p_[2]) for p_ in prompts], sp)
elapsed = time.perf_counter() - t0
cfg_topk = a.start
for (L, w, pid), o in zip(prompts, outs):
    true_lp, top_ids, top_lp = [], [], []
    for pos in range(cfg_topk, L):  # prompt_logprobs[pos] scores token pos given tokens < pos
        d = o.prompt_logprobs[pos]
        true_lp.append(d[pid[pos]].logprob)
        best = sorted(d.items(), key=lambda kv: -kv[1].logprob)[:a.topk_logprobs]
        top_ids.append([k for k, _ in best]); top_lp.append([v.logprob for _, v in best])
    rows.append(dict(L=L, window=w, start=cfg_topk, true_lp=torch.tensor(true_lp), top_ids=torch.tensor(top_ids),
                     top_lp=torch.tensor(top_lp), gen=list(o.outputs[0].token_ids)))
torch.save(dict(kv_dtype=a.kv_dtype, hf_overrides=a.hf_overrides, index_topk=llm.llm_engine.model_config.hf_config.index_topk, start=a.start, elapsed_s=elapsed,
                gpu=torch.cuda.get_device_name(), rows=rows), a.out)
for r in rows:
    print(f"L={r['L']:6d} w={r['window']} ppl(pos>={r['start']})={torch.exp(-r['true_lp'].mean()):.3f}")
print(f"{a.kv_dtype}: {len(prompts)} prompts in {elapsed:.1f}s -> {a.out}")
