"""Capability-tax sanity on a trained EI checkpoint (EVAL_AND_THESIS 3).

Quick proxy: perplexity on generic (non-persona) text with the EI adapter loaded
vs a fresh base (untrained adapter = numerically the base, since LoRA B and alpha
are zero-init). Large perplexity drift = the adapter damaged general LM ability.
Full HumanEval/MBPP is a separate W3 dataset run; this is the fast lobotomy check.

    python scripts/eval_capability.py --run runs/seed_E1/1 --seed 1
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from engram.config import EngramConfig, ARMS_BY_ID
from engram.model_e1 import EngramE1
from engram.train import checkpoint

GENERIC = [
    "The mitochondria is the powerhouse of the cell, producing energy through respiration.",
    "In 1969, Apollo 11 landed the first humans on the Moon.",
    "A binary search halves the search space each step, giving logarithmic time.",
    "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen.",
    "The French Revolution began in 1789 and reshaped European politics.",
]


@torch.no_grad()
def mean_nll(m: EngramE1, texts) -> float:
    total, n = 0.0, 0
    for t in texts:
        ids = m.tok(t, return_tensors="pt").input_ids.to(m.device)
        logits = m._logits(ids, 0.0, use_chi=False)             # chi off: isolate LM ability
        logp = torch.log_softmax(logits[0].float(), dim=-1)
        for pos in range(1, ids.shape[1]):
            total += -logp[pos - 1, ids[0, pos]].item()
            n += 1
    return total / n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/seed_E1/1")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=1000)
    a = ap.parse_args()
    cfg = ARMS_BY_ID["E1"].build(EngramConfig(seed=a.seed, max_steps=a.steps,
                                              n_update_pairs=25, n_stable_pref=20))

    base = EngramE1(cfg, "cuda")                # fresh adapter == base numerically
    nll_base = mean_nll(base, GENERIC)
    del base; torch.cuda.empty_cache()

    ei = EngramE1(cfg, "cuda")
    checkpoint.load(checkpoint.latest(a.run), ei,
                    torch.optim.AdamW([p for p in ei.parameters() if p.requires_grad]), "cuda")
    nll_ei = mean_nll(ei, GENERIC)

    print(f"generic-text perplexity  base={math.exp(nll_base):.3f}  EI={math.exp(nll_ei):.3f}")
    print(f"NLL drift = {nll_ei - nll_base:+.4f}  (near 0 = adapter left general ability intact)")
    print(f"peak mem: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
