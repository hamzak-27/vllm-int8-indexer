"""Record the indexer's top-k selection inside the real vLLM engine, per layer and query position.

In-process engine (VLLM_ENABLE_V1_MULTIPROCESSING=0) in eager mode; wraps
DeepseekV32Attention._sparse_indexer_and_attn and copies topk_indices_buffer after each call.
One prompt at a time, so every row belongs to that prompt. compare_topk.py compares two runs.

  python e2e_topk.py --model /workspace/ds15b --kv-dtype fp8  --out topk_fp8.pt
  python e2e_topk.py --model /workspace/ds15b --kv-dtype int8 --out topk_int8.pt
"""
import argparse, os

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import torch

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--kv-dtype", required=True)
p.add_argument("--lens", default="8192,16384")
p.add_argument("--windows", type=int, default=2)
p.add_argument("--rows", type=int, default=256, help="query rows kept per prompt per layer (evenly spaced, pos >= topk)")
p.add_argument("--out", required=True)
a = p.parse_args()

from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from vllm.models.deepseek_v32 import attention as A

rec = {}  # (layer prefix) -> list of (positions, indices) for the current prompt
orig = A.DeepseekV32Attention._sparse_indexer_and_attn


def hooked(self, positions, *args, **kw):
    out = orig(self, positions, *args, **kw)
    n = positions.shape[0]
    if self.topk_indices_buffer is not None and n > 1:  # prefill chunks only
        rec.setdefault(self.layer_name if hasattr(self, "layer_name") else id(self), []).append(
            (positions.detach().cpu().clone(), self.topk_indices_buffer[:n].detach().cpu().clone()))
    return out


A.DeepseekV32Attention._sparse_indexer_and_attn = hooked

lens = [int(x) for x in a.lens.split(",")]
tok = AutoTokenizer.from_pretrained(a.model)
text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")["text"])
ids = tok(text, add_special_tokens=False)["input_ids"]
llm = LLM(model=a.model, attention_config={"indexer_kv_dtype": a.kv_dtype}, max_model_len=max(lens) + 16,
          gpu_memory_utilization=0.85, max_num_seqs=1, enforce_eager=True, trust_remote_code=True,
          enable_prefix_caching=False)
topk = llm.llm_engine.model_config.hf_config.index_topk
sp = SamplingParams(max_tokens=1, temperature=0.0)
results, off = [], 0
for L in lens:
    for w in range(a.windows):
        rec.clear()
        llm.generate([TokensPrompt(prompt_token_ids=ids[off:off + L])], sp, use_tqdm=False); off += L
        keep = torch.linspace(topk, L - 1, a.rows).long()
        layers = {}
        for name, chunks in rec.items():
            pos = torch.cat([c[0] for c in chunks]); idx = torch.cat([c[1] for c in chunks])
            row_of = {int(q): i for i, q in enumerate(pos.tolist())}
            layers[str(name)] = (keep, idx[[row_of[int(q)] for q in keep]])
        results.append(dict(L=L, window=w, layers=layers))
        print(f"L={L} w={w}: layers {len(layers)}, chunks/layer {len(next(iter(rec.values())))}", flush=True)
torch.save(dict(kv_dtype=a.kv_dtype, topk=topk, results=results), a.out)
print("saved", a.out)
