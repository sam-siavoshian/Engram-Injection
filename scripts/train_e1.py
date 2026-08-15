"""W1 entry point: train one arm x seed, then a quick recall + T-CONF eval.

    python scripts/train_e1.py --arm E1 --seed 0 --steps 800

Runs the arm from the registry, checkpoints under runs/<arm>/<seed>/, and prints
recall@N plus a first temporal signal (T-CONF current-value accuracy). Kept
short for W1; the full ChronoRecall harness is eval/harness.py.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from engram.config import EngramConfig, ARMS_BY_ID
from engram.data.facts import build_persona_facts, current_value, DAY
from engram.data.chrono_recall import build_chrono_recall
from engram.data.episodes import in_holdout
from engram.model_e1 import EngramE1
from engram.train import checkpoint
from engram.train.trainer_e1 import train
from engram.eval.scorers import match


def evaluate(cfg, run_dir, device="cuda"):
    facts = build_persona_facts(cfg.seed, cfg.window_days)
    model = EngramE1(cfg, device)
    ck = checkpoint.latest(run_dir)
    checkpoint.load(ck, model, torch.optim.AdamW([p for p in model.parameters() if p.requires_grad]), device)

    # recall@100: query each fact at a held-out-band-respecting later time
    rng = np.random.default_rng(cfg.seed + 99)
    hits = 0
    for f in facts:
        tau = min(cfg.window_days * DAY, f.t_i + 3 * DAY)
        pred = model.generate(f.question, tau)
        hits += match(pred, f.answer)
    recall = hits / len(facts)

    # T-CONF current-value accuracy: does the newest value win at query time
    conf = [it for it in build_chrono_recall(facts, cfg.seed)
            if it["family"] == "T-CONF" and it["meta"]["kind"] == "current"]
    chits = 0
    for it in conf:
        pred = model.generate(it["question"], it["tau_now"])
        chits += match(pred, it["gold"]["answer"] or "")
    tconf = chits / max(1, len(conf))
    return {"recall@100": round(recall, 3), "T-CONF-current": round(tconf, 3),
            "n_conf": len(conf)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="E1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--runs", default="runs")
    a = ap.parse_args()

    base = EngramConfig(seed=a.seed, max_steps=a.steps, ckpt_every=max(100, a.steps // 4))
    cfg = ARMS_BY_ID[a.arm].build(base)
    run_dir = os.path.join(a.runs, a.arm, str(a.seed))

    print(f"=== train arm={a.arm} seed={a.seed} steps={a.steps} hash={cfg.hash()} ===", flush=True)
    res = train(cfg, run_dir)
    print("train:", res, flush=True)
    print("eval :", evaluate(cfg, run_dir), flush=True)
    print(f"peak mem: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
