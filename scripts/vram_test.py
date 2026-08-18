"""VRAM overhead: EI vs long-context ("vanilla with N-token context").

The infra-cost claim. Putting a long history in the prompt costs a KV cache that
grows linearly with context length and lives in VRAM every turn. EI carries the
same information in a fixed small adapter with a ~6-token prompt. We measure peak
GPU memory of the frozen base at increasing context lengths, contrast with EI's
fixed footprint, and project to 100k tokens.

    python scripts/vram_test.py --run runs_abstain/seed_E1/0 --seed 0
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from engram.config import EngramConfig, ARMS_BY_ID
from engram.data.facts import DAY
from engram.model_e1 import EngramE1
from engram.train import checkpoint


@torch.no_grad()
def peak_vram_at_context(model, tok, n_ctx, device="cuda"):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    ids = torch.randint(0, tok.vocab_size, (1, n_ctx), device=device)
    model(input_ids=ids, use_cache=True)          # prefill: builds the KV cache
    return torch.cuda.max_memory_allocated() / 2**30


def kv_bytes_per_token(cfg_obj):
    # 2 (K+V) * layers * kv_heads * head_dim * 2 bytes (bf16)
    L = cfg_obj.num_hidden_layers
    kvh = getattr(cfg_obj, "num_key_value_heads", cfg_obj.num_attention_heads)
    hd = cfg_obj.hidden_size // cfg_obj.num_attention_heads
    return 2 * L * kvh * hd * 2


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs_abstain/seed_E1/0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1000)
    a = ap.parse_args()

    name = "Qwen/Qwen2.5-3B-Instruct"
    tok = AutoTokenizer.from_pretrained(name)
    base = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda").eval()

    base_load = torch.cuda.max_memory_allocated() / 2**30
    kv_tok = kv_bytes_per_token(base.config)

    lengths = [512, 2048, 8192, 32768]
    ctx = {}
    for L in lengths:
        try:
            ctx[L] = round(peak_vram_at_context(base, tok, L), 3)
        except RuntimeError as e:                 # OOM at long context is itself the point
            ctx[L] = f"OOM ({str(e)[:40]})"

    # EI footprint: base + adapter (loaded), a ~6-token prompt
    del base; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    cfg = ARMS_BY_ID["E1"].build(EngramConfig(seed=a.seed, max_steps=a.steps,
                                              n_update_pairs=25, n_stable_pref=20))
    m = EngramE1(cfg, "cuda")
    checkpoint.load(checkpoint.latest(a.run), m,
                    torch.optim.AdamW([p for p in m.parameters() if p.requires_grad]), "cuda")
    m.generate("What is my favorite food?", 30 * DAY, max_new=4)
    ei_vram = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    adapter_mb = round(sum(p.numel() * p.element_size() for p in m.parameters() if p.requires_grad) / 2**20, 1)

    proj_100k_gb = round(kv_tok * 100_000 / 2**30, 2)
    report = {
        "kv_bytes_per_token": kv_tok,
        "base_load_gb": round(base_load, 3),
        "vanilla_context_vram_gb": ctx,
        "ei_vram_gb": ei_vram,
        "ei_adapter_mb": adapter_mb,
        "ei_prompt_tokens": 6,
        "projected_kv_at_100k_tokens_gb": proj_100k_gb,
    }
    print("=== VRAM: EI vs long-context ===")
    print(json.dumps(report, indent=2))
    print(f"KV cache is {kv_tok/1024:.1f} KiB/token -> a 100k-token context is ~{proj_100k_gb} GB of VRAM "
          f"every turn. EI holds the same facts in a {adapter_mb} MB adapter, ~6-token prompt, VRAM {ei_vram} GB fixed.")
    Path("reports").mkdir(exist_ok=True)
    json.dump(report, open("reports/vram_test.json", "w"), indent=2)
