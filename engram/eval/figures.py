"""Paper figures from run artifacts (ENGINEERING 6: the plots double as the dashboard).

    python -m engram.eval.figures runs/w2_E1/0/metrics.jsonl reports/w2_seed0.json out/

Produces:
  training_curve.png   loss + alpha-gate vs step (shows the gate waking from zero)
  clock_delta.png      E1 vs A1 clock-shift delta with the CI (the headline)
"""
from __future__ import annotations

import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def training_curve(metrics_path: str, out: str):
    steps, loss, alpha = [], [], []
    with open(metrics_path) as f:
        for line in f:
            r = json.loads(line)
            if "loss" in r and "step" in r:
                steps.append(r["step"]); loss.append(r["loss"]); alpha.append(r.get("alpha_mean", 0.0))
    fig, ax1 = plt.subplots(figsize=(6, 3.4))
    ax1.plot(steps, loss, color="#C53030", lw=1.6, label="train loss")
    ax1.set_xlabel("step"); ax1.set_ylabel("loss", color="#C53030")
    ax2 = ax1.twinx()
    ax2.plot(steps, alpha, color="#2B6CB0", lw=1.6, label="alpha gate")
    ax2.set_ylabel("mean alpha gate", color="#2B6CB0")
    ax1.set_title("E1 training: loss down, chrono gate wakes from zero")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def clock_delta(report_path: str, out: str):
    with open(report_path) as f:
        rep = json.load(f)
    e1 = rep["E1"]["clock_shift_ll"]["mean_delta"]
    a1 = rep["A1"]["clock_shift_ll"]["mean_delta"]
    ci = rep["ll_delta_bootstrap"]["ci95"]
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    ax.bar(["A1\n(channel off)", "E1\n(channel on)"], [a1, e1],
           color=["#A0AEC0", "#2F855A"], width=0.6)
    ax.errorbar(1, e1, yerr=[[e1 - ci[0]], [ci[1] - e1]], color="black", capsize=5, lw=1.5)
    ax.axhline(0, color="#4A5568", lw=0.8)
    ax.set_ylabel("clock-shift delta  (logP new - old)")
    p = rep["ll_delta_bootstrap"]["p_gt0"]
    ax.set_title(f"Clock effect: E1={e1:+.3f} vs A1={a1:+.3f}  (p={p:.3f})")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


if __name__ == "__main__":
    import os
    metrics_path, report_path, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out_dir, exist_ok=True)
    training_curve(metrics_path, os.path.join(out_dir, "training_curve.png"))
    clock_delta(report_path, os.path.join(out_dir, "clock_delta.png"))
    print(f"wrote figures to {out_dir}")
