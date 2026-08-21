"""Multi-seed replication of the W2 clock effect (E1 only).

A1's per-pair clock delta is exactly 0 by construction (no tau input; verified
empirically |delta|max=0.0000), so replication only needs E1 at new seeds, each
tested against that analytic-zero control.

    python scripts/run_seeds.py --seeds 1,2 --steps 1000
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from engram.config import EngramConfig, ARMS_BY_ID
from engram.train.trainer_e1 import train
from engram.eval import harness


def boot_vs_zero(deltas, seed=0, iters=5000):
    d = np.array(deltas)
    rng = np.random.default_rng(seed)
    means = np.sort([d[rng.integers(0, len(d), len(d))].mean() for _ in range(iters)])
    return {"mean": float(d.mean()), "ci95": [float(means[125]), float(means[4875])],
            "p_gt0": float((means > 0).mean())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--arm", default="E1")
    ap.add_argument("--pairs", type=int, default=25)   # n_update_pairs (Phase 11 scale: 100)
    ap.add_argument("--lr", type=float, default=None)  # Phase 6 LR sweep
    ap.add_argument("--rank", type=int, default=None)  # Phase 6 LoRA-capacity sweep
    ap.add_argument("--tag", default="")               # output-file suffix (seed sharding / sweep labels)
    ap.add_argument("--base-model", default=None)      # model-size / cross-family scaling (E1 auto-resolves layers)
    ap.add_argument("--runs", default="runs/seed")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    sfx = ("" if a.pairs == 25 else f"_p{a.pairs}") + (f"_{a.tag}" if a.tag else "")

    rows = []
    for seed in seeds:
        kw = dict(seed=seed, max_steps=a.steps, ckpt_every=max(200, a.steps // 3),
                  n_update_pairs=a.pairs, n_stable_pref=20)
        if a.lr is not None:
            kw["lr"] = a.lr
        if a.rank is not None:
            kw["lora_rank"] = a.rank
        if a.base_model:
            kw["base_model"] = a.base_model
        base = EngramConfig(**kw)
        cfg = ARMS_BY_ID[a.arm].build(base)
        run_dir = f"{a.runs}_{a.arm}{sfx}/{seed}"
        print(f"=== E1 seed={seed} steps={a.steps} hash={cfg.hash()} ===", flush=True)
        print("train:", train(cfg, run_dir), flush=True)

        m = harness.load_arm(cfg, run_dir)
        ll = harness.eval_clock_shift_ll(m, cfg)
        rec = harness.eval_recall(m, cfg)
        del m; torch.cuda.empty_cache()
        b = boot_vs_zero(ll["_deltas"], seed=seed)
        row = {"seed": seed, "recall": round(rec, 3), "mean_delta": round(ll["mean_delta"], 4),
               "ci95": [round(x, 4) for x in b["ci95"]], "p_gt0": round(b["p_gt0"], 4),
               "prefers_old_before": ll["prefers_old_before"], "prefers_new_after": ll["prefers_new_after"]}
        rows.append(row)
        print("RESULT:", json.dumps(row), flush=True)

    # across-seed summary (include seed 0 = +0.062 from the prior run for the record)
    all_means = [r["mean_delta"] for r in rows]
    summary = {"steps": a.steps, "arm": a.arm, "A1_delta": 0.0,
               "seeds": rows, "mean_delta_across_seeds": round(float(np.mean(all_means)), 4)}
    os.makedirs("reports", exist_ok=True)
    with open(f"reports/w2_multiseed_{a.arm}{sfx}.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== MULTISEED SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"peak mem: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
