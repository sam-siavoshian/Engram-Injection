"""E2 forgetting demonstration on Qwen (the privacy / right-to-be-forgotten result).

Stores novel facts (base model cannot know them) in the engram bank, confirms the
base recalls ~0 and the bank recalls high, then deletes half the units and shows
deleted-fact recall collapses to base level while retained facts are untouched.
Deletion is exact by construction (MATH Prop 4); this measures it end-to-end on Qwen.

    python scripts/deletion_demo.py --n 60 --steps 700 --seed 0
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


def recall_rate(m, facts, ids=None):
    subset = facts if ids is None else [f for f in facts if f.id in ids]
    hits = sum(match(m.generate(f.question, f.t_i, max_new=14), f.answer) for f in subset)
    return hits / max(1, len(subset))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--steps", type=int, default=700)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

    facts = build_novel_facts(a.n, a.seed)
    # top_k=1: each fact recalls from its own single best unit, so deleting other
    # units cannot touch it. This is what makes on-Qwen forgetting local (top_k>1
    # entangles facts across a shared pool and deletion shreds it).
    cfg = EngramConfig(seed=a.seed, batch_size=16, lr=3e-4)
    m = EngramE2(cfg, facts, "cuda", content_mode=True)   # content-addressed routing

    base_recall = recall_rate(m, facts)          # bank at init (V=0) ~ base model
    print(f"base recall (bank inert): {base_recall:.3f}  (novel facts; expect ~0)", flush=True)

    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=cfg.lr)
    rng = np.random.default_rng(a.seed)
    for step in range(a.steps):
        opt.zero_grad(set_to_none=True)
        for _ in range(cfg.batch_size):
            f = facts[rng.integers(len(facts))]
            (m.loss(f.question, f.answer, f.t_i) / cfg.batch_size).backward()
        torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], 1.0)
        opt.step()
        if step % 100 == 0:
            print(f"  step {step}", flush=True)

    full_recall = recall_rate(m, facts)
    print(f"trained bank recall: {full_recall:.3f}  (expect high)", flush=True)

    # delete half the facts, aggregated forgetting measurement
    ids = sorted(f.id for f in facts)
    deleted = set(ids[::2])                       # every other fact
    retained = set(ids) - deleted
    for fid in deleted:
        m.delete_fact(fid)

    del_recall = recall_rate(m, facts, deleted)
    ret_recall = recall_rate(m, facts, retained)
    report = {
        "n_facts": a.n, "steps": a.steps, "seed": a.seed,
        "base_recall": round(base_recall, 3),
        "trained_recall": round(full_recall, 3),
        "after_delete": {"deleted_recall": round(del_recall, 3),
                         "retained_recall": round(ret_recall, 3),
                         "n_deleted": len(deleted), "n_retained": len(retained)},
    }
    print("\n=== FORGETTING DEMO ===")
    print(json.dumps(report, indent=2))
    print(f"deleted facts recall {del_recall:.3f} (-> base {base_recall:.3f}), "
          f"retained {ret_recall:.3f} (should stay near {full_recall:.3f})")
    Path("reports").mkdir(exist_ok=True)
    json.dump(report, open(f"reports/deletion_demo_seed{a.seed}.json", "w"), indent=2)
    print(f"peak mem: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
