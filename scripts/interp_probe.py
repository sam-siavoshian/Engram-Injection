"""Run interpretability probes on a trained E1 checkpoint (after W2).

    python scripts/interp_probe.py --run runs/w2_E1/0 --seed 0

alpha-zero should collapse the clock-shift flip metric (causal proof). Day-scale
chi knockout should hurt day-band behavior more than the intact channel.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from engram.config import EngramConfig, ARMS_BY_ID
from engram.eval import harness
from engram.interp.gate_ablation import alpha_zero, chi_knockout, chi_dims_for_scale
from engram.data.facts import DAY

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/w2_E1/0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=800)
    a = ap.parse_args()

    cfg = ARMS_BY_ID["E1"].build(EngramConfig(seed=a.seed, max_steps=a.steps,
                                              n_update_pairs=25, n_stable_pref=20))
    m = harness.load_arm(cfg, a.run)

    base = harness.eval_clock_shift(m, cfg)
    print(f"intact         flip={base['flip_acc']:.2f} prior={base['prior_acc']:.2f}")

    with alpha_zero(m):
        az = harness.eval_clock_shift(m, cfg)
    print(f"alpha-zero     flip={az['flip_acc']:.2f} prior={az['prior_acc']:.2f}   "
          f"(collapse = channel is causal)")

    day = chi_dims_for_scale(int(DAY))
    with chi_knockout(m, day):
        ko = harness.eval_clock_shift(m, cfg)
    print(f"day-dims-knock flip={ko['flip_acc']:.2f} prior={ko['prior_acc']:.2f}   "
          f"(knocked chi dims {day})")
    print(f"peak mem: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
