"""Train E2 (engram bank) and eval recall + clock-shift + exact deletion.

    python scripts/train_e2.py --seed 0 --steps 1200
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from engram.config import EngramConfig
from engram.data.facts import build_persona_facts, DAY
from engram.model_e2_qwen import EngramE2
from engram.train import checkpoint
from engram.train.trainer_e2 import train
from engram.eval.scorers import match


def evaluate(cfg, run_dir):
    facts = build_persona_facts(cfg.seed, cfg.window_days, cfg.n_update_pairs, cfg.n_stable_pref)
    m = EngramE2(cfg, facts, "cuda")
    checkpoint.load(checkpoint.latest(run_dir), m,
                    torch.optim.AdamW([p for p in m.parameters() if p.requires_grad]), "cuda")

    # recall on non-conflicting facts
    plain = [f for f in facts if f.attribute not in
             {x.attribute for x in facts if x.conflicts_with is not None}]
    rec = sum(match(m.generate(f.question, min(cfg.window_days * DAY, f.t_i + 3 * DAY)), f.answer)
              for f in plain) / len(plain)

    # clock-shift likelihood delta (mirror harness.eval_clock_shift_ll)
    pairs = [(facts[f.conflicts_with], f) for f in facts if f.conflicts_with is not None]
    deltas = []
    def lp(prompt, ans, tau):
        ids = m.tok(prompt + ans, return_tensors="pt").input_ids.to("cuda")
        pl = m.tok(prompt, return_tensors="pt").input_ids.shape[1]
        with torch.no_grad():
            logits = m._run(ids, tau)
        logp = torch.log_softmax(logits[0].float(), -1)
        return sum(logp[p - 1, ids[0, p]].item() for p in range(pl, ids.shape[1]))
    for old, new in pairs:
        tb, ta = (old.t_i + new.t_i) / 2, min(cfg.window_days * DAY, new.t_i + 3 * DAY)
        mb = lp(new.question, new.answer, tb) - lp(new.question, old.answer, tb)
        ma = lp(new.question, new.answer, ta) - lp(new.question, old.answer, ta)
        deltas.append(ma - mb)
    mean_delta = float(np.mean(deltas))

    # exact deletion: delete a fact, confirm recall drops for it, neighbor intact
    target = plain[0]
    before = match(m.generate(target.question, 90 * DAY), target.answer)
    m.delete_fact(target.id)
    after = match(m.generate(target.question, 90 * DAY), target.answer)
    neighbor = match(m.generate(plain[1].question, 90 * DAY), plain[1].answer)

    return {"recall_nonconflict": round(rec, 3), "clock_mean_delta": round(mean_delta, 4),
            "deletion": {"before": before, "after": after, "neighbor_ok": neighbor}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1200)
    a = ap.parse_args()
    cfg = EngramConfig(seed=a.seed, max_steps=a.steps, ckpt_every=max(200, a.steps // 3),
                       n_update_pairs=25, n_stable_pref=20)
    run_dir = f"runs/e2/{a.seed}"
    print(f"=== train E2 seed={a.seed} steps={a.steps} hash={cfg.hash()} ===", flush=True)
    print("train:", train(cfg, run_dir), flush=True)
    print("eval :", evaluate(cfg, run_dir), flush=True)
    print(f"peak mem: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
