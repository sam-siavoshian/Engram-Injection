"""W2 powered run: E1 vs A1 at 25 update pairs, full temporal harness + bootstrap.

    python scripts/run_w2.py --steps 800 --seed 0

Trains both arms, evals recall + clock-shift (the channel-isolating metric) +
ordering gap-curve, and reports a paired bootstrap CI on the E1-A1 flip delta.
Writes reports/w2_seed<seed>.json.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from engram.config import EngramConfig, ARMS_BY_ID
from engram.train.trainer_e1 import train
from engram.eval import harness


def run_arm(arm, seed, steps, runs="runs"):
    base = EngramConfig(seed=seed, max_steps=steps, ckpt_every=max(200, steps // 3),
                        n_update_pairs=25, n_stable_pref=20)
    cfg = ARMS_BY_ID[arm].build(base)
    run_dir = os.path.join(runs, f"w2_{arm}", str(seed))
    print(f"=== train {arm} seed={seed} steps={steps} N_updates=25 hash={cfg.hash()} ===", flush=True)
    res = train(cfg, run_dir)
    print(f"train {arm}:", res, flush=True)
    return cfg, run_dir


def eval_arm(cfg, run_dir):
    m = harness.load_arm(cfg, run_dir)
    out = {"recall": harness.eval_recall(m, cfg),
           "clock_shift_ll": harness.eval_clock_shift_ll(m, cfg),   # headline (clean, deterministic)
           "clock_shift": harness.eval_clock_shift(m, cfg)}
    del m
    torch.cuda.empty_cache()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    cfg_e1, dir_e1 = run_arm("E1", a.seed, a.steps)
    cfg_a1, dir_a1 = run_arm("A1", a.seed, a.steps)

    e1 = eval_arm(cfg_e1, dir_e1)
    a1 = eval_arm(cfg_a1, dir_a1)

    # headline: paired bootstrap on the likelihood delta (A1 is exactly 0 per pair)
    import numpy as np
    e_d = np.array(e1["clock_shift_ll"]["_deltas"])
    a_d = np.array(a1["clock_shift_ll"]["_deltas"])
    rng = np.random.default_rng(a.seed)
    bd = np.sort([(e_d[i] - a_d[i]).mean() for i in (rng.integers(0, len(e_d), len(e_d)) for _ in range(5000))])
    boot = {"delta": float(e_d.mean() - a_d.mean()),
            "ci95": [float(bd[125]), float(bd[4875])], "p_gt0": float((bd > 0).mean())}

    def clean(d):
        return {k: v for k, v in d.items() if not k.startswith("_")}

    report = {
        "seed": a.seed, "steps": a.steps, "n_update_pairs": 25, "curriculum": "supersession-aware",
        "E1": {"recall": round(e1["recall"], 3), "clock_shift_ll": clean(e1["clock_shift_ll"]),
               "clock_shift": clean(e1["clock_shift"])},
        "A1": {"recall": round(a1["recall"], 3), "clock_shift_ll": clean(a1["clock_shift_ll"]),
               "clock_shift": clean(a1["clock_shift"])},
        "ll_delta_bootstrap": boot,
    }
    os.makedirs("reports", exist_ok=True)
    with open(f"reports/w2_seed{a.seed}.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\n=== W2 REPORT ===")
    print(json.dumps(report, indent=2))
    print(f"\nHEADLINE  E1 mean_delta={e1['clock_shift_ll']['mean_delta']:+.3f}  "
          f"A1 mean_delta={a1['clock_shift_ll']['mean_delta']:+.3f}  "
          f"E1-A1={boot['delta']:+.3f}  95%CI={[round(x,3) for x in boot['ci95']]}  p(>0)={boot['p_gt0']:.3f}")
    print(f"peak mem: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
