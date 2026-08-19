"""Capability-vs-memory sweep: the "when does it get dumb" curve.

For each memory size N, train a fresh E1 adapter to store N novel facts, then measure
two things on the SAME adapter:
  - recall@N on the injected facts (did it actually learn them?)
  - generic-text perplexity vs the base model, with the time channel OFF (did loading
    all that memory into the weights damage general language ability?)

The knee in the perplexity curve answers Sam's question directly: how much memory can
you inject before the model starts getting dumb. Base is a fresh adapter, which is
numerically the untouched model (LoRA B and the injection gate alpha are zero-init), so
base perplexity is the honest zero-memory reference.

    python scripts/capability_sweep.py --sizes 20,60,140,300 --seed 0
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from engram.config import EngramConfig, ARMS_BY_ID
from engram.model_e1 import EngramE1
from engram.data.novel_facts import build_novel_facts
from engram.eval.scorers import match

# Held-out general text the adapter never trains on: science, history, code, math,
# everyday reasoning. Perplexity here measures untouched general ability.
GENERIC = [
    "The mitochondria is the powerhouse of the cell, producing energy through respiration.",
    "In 1969, Apollo 11 landed the first humans on the Moon.",
    "A binary search halves the search space each step, giving logarithmic time.",
    "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen.",
    "The French Revolution began in 1789 and reshaped European politics.",
    "Water boils at 100 degrees Celsius at sea-level atmospheric pressure.",
    "A stack is last-in first-out; a queue is first-in first-out.",
    "The speed of light in a vacuum is about 299,792 kilometers per second.",
    "Shakespeare wrote Hamlet, Macbeth, and King Lear around the turn of the 17th century.",
    "To reverse a linked list, walk it once while re-pointing each node to its predecessor.",
    "The human heart has four chambers: two atria and two ventricles.",
    "Gravity causes objects to accelerate toward Earth at roughly 9.8 meters per second squared.",
    "In Python, a dictionary maps keys to values with average constant-time lookup.",
    "The Great Wall of China was built over many centuries to defend the northern border.",
    "Prime numbers have exactly two divisors: one and themselves.",
    "DNA carries genetic information in sequences of four bases: A, C, G, and T.",
    "A hash table trades memory for speed, resolving collisions with chaining or probing.",
    "The Pacific is the largest and deepest of Earth's oceans.",
    "Compound interest grows a balance faster than simple interest over the same period.",
    "In chess, the knight moves in an L shape and can jump over other pieces.",
    "The boiling point of a liquid drops as atmospheric pressure decreases with altitude.",
    "Recursion solves a problem by reducing it to smaller instances of the same problem.",
    "The Amazon rainforest produces a large share of the world's atmospheric oxygen.",
    "A transistor acts as a switch or amplifier and is the building block of modern chips.",
    "The Pythagorean theorem relates the sides of a right triangle: a squared plus b squared equals c squared.",
    "Vaccines train the immune system by exposing it to a harmless piece of a pathogen.",
    "Merge sort divides a list in half, sorts each half, and merges them in linear time.",
    "The Roman Empire reached its greatest territorial extent under the emperor Trajan.",
    "Electrons carry negative charge and orbit the positively charged nucleus of an atom.",
    "A cache stores recent results so repeated work can be skipped on later requests.",
]


@torch.no_grad()
def mean_nll(m: EngramE1, texts) -> float:
    total, n = 0.0, 0
    for t in texts:
        ids = m.tok(t, return_tensors="pt").input_ids.to(m.device)
        logits = m._logits(ids, 0.0, use_chi=False)          # chi off: isolate LM ability
        logp = torch.log_softmax(logits[0].float(), dim=-1)
        for pos in range(1, ids.shape[1]):
            total += -logp[pos - 1, ids[0, pos]].item()
            n += 1
    return total / n


def train_and_measure(n, seed, steps, base_nll):
    torch.manual_seed(seed)
    np.random.seed(seed)
    facts = build_novel_facts(n, seed)
    n = len(facts)                                            # generator may cap n
    cfg = ARMS_BY_ID["E1"].build(EngramConfig(seed=seed, batch_size=16, lr=3e-4))
    m = EngramE1(cfg, "cuda")
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=cfg.lr)
    rng = np.random.default_rng(seed)
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        for _ in range(cfg.batch_size):
            f = facts[rng.integers(len(facts))]
            (m.loss(f.question, f.answer, f.t_i) / cfg.batch_size).backward()
        torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], 1.0)
        opt.step()
    recall = sum(match(m.generate(f.question, f.t_i, max_new=14), f.answer) for f in facts) / n
    ei_nll = mean_nll(m, GENERIC)
    del m, opt
    torch.cuda.empty_cache()
    return {"N": n, "steps": steps, "recall": round(recall, 3),
            "base_ppl": round(math.exp(base_nll), 3), "ei_ppl": round(math.exp(ei_nll), 3),
            "nll_drift": round(ei_nll - base_nll, 4)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="5,20,60,150,300")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    sizes = [int(s) for s in a.sizes.split(",")]

    try:                                                     # shared box: do not hog memory
        torch.cuda.set_per_process_memory_fraction(0.40, 0)
    except Exception as e:
        print(f"(mem cap skipped: {e})", flush=True)

    base = EngramE1(ARMS_BY_ID["E1"].build(EngramConfig(seed=a.seed)), "cuda")
    base_nll = mean_nll(base, GENERIC)
    del base
    torch.cuda.empty_cache()
    print(f"BASE generic perplexity = {math.exp(base_nll):.3f}  (zero-memory reference)", flush=True)

    rows = []
    for n in sizes:
        steps = max(150, min(300, n))                        # lean: enough to memorize, fast enough to sweep
        r = train_and_measure(n, a.seed, steps, base_nll)
        rows.append(r)
        print("CAPABILITY:", json.dumps(r), flush=True)

    def knee(th):
        hit = [r["N"] for r in rows if r["nll_drift"] >= th]
        return hit[0] if hit else None

    out = {"seed": a.seed, "metric": "generic-text perplexity, chi off",
           "base_ppl": round(math.exp(base_nll), 3), "rows": rows,
           "knee_nll_drift_0.10": knee(0.10), "knee_nll_drift_0.25": knee(0.25),
           "knee_nll_drift_0.50": knee(0.50)}
    Path("reports").mkdir(exist_ok=True)
    Path("reports/capability_sweep.json").write_text(json.dumps(out, indent=2))
    Path("reports/.capsweep_done").write_text("ok")
    print("SAVED reports/capability_sweep.json", flush=True)
    print(json.dumps(out, indent=2), flush=True)
