"""Capacity stress test: recall@N for the content-addressed engram bank.

Stores N novel facts (base cannot know them) and measures recall as N grows, to
find where a fixed bank saturates. Uses the content-addressed E2 (clean addressing),
so this isolates storage capacity from the temporal machinery.

    python scripts/capacity_sweep.py --sizes 60,150,300 --seed 0
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from engram.config import EngramConfig
from engram.data.novel_facts import build_novel_facts
from engram.model_e2_qwen import EngramE2
from engram.eval.scorers import match


def train_and_measure(n, seed, steps):
    torch.manual_seed(seed); np.random.seed(seed)
    facts = build_novel_facts(n, seed)
    cfg = EngramConfig(seed=seed, batch_size=16, lr=3e-4)
    m = EngramE2(cfg, facts, "cuda", content_mode=True)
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
    bytes_per_fact = sum(p.numel() * p.element_size() for p in m.parameters() if p.requires_grad) / n
    del m, opt; torch.cuda.empty_cache()
    return {"N": n, "steps": steps, "recall": round(recall, 3),
            "kib_per_fact": round(bytes_per_fact / 1024, 1)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="60,150,300")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    sizes = [int(s) for s in a.sizes.split(",")]

    rows = []
    for n in sizes:
        steps = max(500, n * 10)          # more facts need more passes
        r = train_and_measure(n, a.seed, steps)
        rows.append(r)
        print("CAPACITY:", json.dumps(r), flush=True)

    Path("reports").mkdir(exist_ok=True)
    json.dump({"seed": a.seed, "sizes": rows}, open("reports/capacity_sweep.json", "w"), indent=2)
    print("\n=== CAPACITY CURVE ===")
    for r in rows:
        print(f"  N={r['N']:4d}  recall={r['recall']:.3f}  {r['kib_per_fact']} KiB/fact")
    print(f"peak mem: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
