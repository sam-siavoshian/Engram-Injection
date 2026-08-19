"""Regenerate the paper figures from the measured numbers. Deterministic, no data files.

    python scripts/make_figures.py

Writes paper/figures/w2_delta.png (the replication story) and paper/figures/capability.png
(the capability-vs-memory curve). Muted palette, thin rules, no chart-junk.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = Path(__file__).resolve().parent.parent / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

INK = "#2b2b2b"
SIG = "#2f6f7f"      # desaturated teal: CI clears zero
NUL = "#b0b0b0"      # grey: CI straddles zero
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#888", "axes.linewidth": 0.8,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK, "axes.labelcolor": INK,
})


def replication():
    # (group index, mean, lo, hi) for each arm
    rows = [
        (0, 0.007, -0.025, 0.040),                      # supersession-blind
        (1, 0.062, 0.020, 0.111),                       # window-sampled seed 0
        (1, -0.008, -0.043, 0.030),                     # window-sampled seed 1
        (1, -0.013, -0.050, 0.022),                     # window-sampled seed 2
        (2, 0.126, 0.053, 0.208),                       # contrastive seed 0
        (2, 0.069, 0.006, 0.130),                       # contrastive seed 1
        (2, 0.081, 0.016, 0.159),                       # contrastive seed 2
    ]
    offs = {0: [0.0], 1: [-0.22, 0.0, 0.22], 2: [-0.22, 0.0, 0.22]}
    seen = {0: 0, 1: 0, 2: 0}

    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.axhline(0, color="#999", lw=1.0, ls=(0, (4, 3)), zorder=1)
    for g, m, lo, hi in rows:
        x = g + offs[g][seen[g]]
        seen[g] += 1
        c = SIG if lo > 0 else NUL
        ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="o", ms=5.5, color=c,
                    ecolor=c, elinewidth=1.4, capsize=3.5, zorder=3)
    # A1 control marker on the zero line
    ax.plot(-0.6, 0, marker="s", ms=5, color=INK, zorder=3)
    ax.annotate("A1 control\n(exactly 0)", (-0.6, 0), xytext=(-0.6, 0.055),
                ha="center", fontsize=8.5, color=INK)

    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["supersession-\nblind", "window-\nsampled", "contrastive"])
    ax.set_xlim(-0.95, 2.55)
    ax.set_ylabel(r"clock-shift margin  $\Delta$  (nats)")
    ax.set_title("A single-seed positive that three seeds erase", fontsize=10.5, pad=8)
    ax.annotate("seed 0 looks\nsignificant", (0.78, 0.062), xytext=(0.30, 0.16),
                fontsize=8, color="#666",
                arrowprops=dict(arrowstyle="-", color="#aaa", lw=0.8))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "w2_delta.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def capability():
    N = [5, 20, 60, 150]
    recall = [1.00, 1.00, 0.883, 0.387]
    drift = [0.091, 0.181, 0.079, 0.057]

    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.plot(N, recall, "o-", color=SIG, lw=1.6, ms=6, label="recall of stored facts")
    ax.set_xlabel("facts injected  $N$")
    ax.set_ylabel("recall", color=SIG)
    ax.tick_params(axis="y", labelcolor=SIG)
    ax.set_ylim(0, 1.08)
    ax.set_xscale("log")
    ax.set_xticks(N)
    ax.set_xticklabels([str(n) for n in N])

    ax2 = ax.twinx()
    ax2.plot(N, drift, "s--", color="#b5651d", lw=1.4, ms=5.5, label="general-ability tax")
    ax2.set_ylabel("NLL drift vs base", color="#b5651d")
    ax2.tick_params(axis="y", labelcolor="#b5651d")
    ax2.set_ylim(0, 0.30)

    ax.set_title("Storage saturates before general ability bends", fontsize=10.5, pad=8)
    for s in ("top",):
        ax.spines[s].set_visible(False)
        ax2.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "capability.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    replication()
    capability()
    print("wrote", FIG / "w2_delta.png", "and", FIG / "capability.png")
