"""TAQA ("Set the Clock", ACL 2024) benchmark for time-keyed parametric memory.

Real world facts that change by year. We inject each question's time-scoped values
into the adapter weights (the winner config: memory-order + margin loss), then ask
"what is the value at year Y?" with the clock set to Y. Metric: current-value
accuracy by year, exactly TAQA's "give the value valid at time T". Baseline is the
same query with the clock channel off (chi_channel=False).

    python scripts/taqa_run.py --arm E1-ord-margin --n 150 --steps 1500 --seed 0
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from huggingface_hub import hf_hub_download

from engram.config import EngramConfig, ARMS_BY_ID
from engram.model_e1 import EngramE1
from engram.eval.scorers import match

YEAR = 365.25 * 86400.0
Y0 = 2000
YEARS = list(range(2000, 2024))


def ty(year):
    return (int(year) - Y0) * YEAR


def load_taqa(n, seed):
    """Return n questions whose answer changes at least once, as (year->value) plus
    a version-per-year (era index that increments on each value change)."""
    p = hf_hub_download("ROIM/temporal-alignment-qa", "data/test.jsonl", repo_type="dataset")
    items = [json.loads(l) for l in open(p)]
    chains = []
    for it in items:
        q, ans = it["question"], it["answer"]
        yv = [(y, ans[str(y)][0]) for y in YEARS if ans.get(str(y))]
        if len(yv) < 2:
            continue
        ver, last, byyear = 0, None, {}
        for (y, v) in yv:
            if v != last:
                ver += 1
                last = v
            byyear[y] = (v, ver)                    # value valid that year + its era index
        if max(x[1] for x in byyear.values()) < 2:  # require >= 1 real change
            continue
        chains.append({"q": q, "byyear": byyear, "years": sorted(byyear)})
    random.Random(seed).shuffle(chains)
    return chains[:n]


def train(model, chains, steps, cfg, seed):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)
    rng = np.random.default_rng(seed)
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        for _ in range(cfg.batch_size):
            ch = chains[rng.integers(len(chains))]
            y = ch["years"][rng.integers(len(ch["years"]))]
            val, ver = ch["byyear"][y]
            (model.loss(ch["q"], " " + val, ty(y), ver) / cfg.batch_size).backward()
        # temporal-margin hinge across one real value change (winner recipe)
        if cfg.temporal_margin_lambda > 0:
            for _ in range(3):
                ch = chains[rng.integers(len(chains))]
                ys = ch["years"]
                cut = [ys[i] for i in range(1, len(ys)) if ch["byyear"][ys[i]][0] != ch["byyear"][ys[i - 1]][0]]
                if not cut:
                    continue
                yc = cut[rng.integers(len(cut))]
                new_v, new_ver = ch["byyear"][yc]
                yb = ys[ys.index(yc) - 1]
                old_v, old_ver = ch["byyear"][yb]
                mu = cfg.temporal_margin_mu
                m_b = model.margin(ch["q"], " " + new_v, " " + old_v, ty(yb), old_ver)
                m_a = model.margin(ch["q"], " " + new_v, " " + old_v, ty(yc), new_ver)
                Lt = torch.clamp(mu + m_b, min=0.0) + torch.clamp(mu - m_a, min=0.0)
                (cfg.temporal_margin_lambda * Lt).backward()
                break
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        if step % 100 == 0:
            print(f"  step {step}", flush=True)


@torch.no_grad()
def evaluate(model, chains, use_chi):
    hits = tot = 0
    saved = model.cfg.chi_channel
    object.__setattr__(model.cfg, "chi_channel", use_chi)
    for ch in chains:
        for y in ch["years"]:
            val, ver = ch["byyear"][y]
            out = model.generate(ch["q"], ty(y), max_new=16, version=ver)
            hits += match(out, val)
            tot += 1
    object.__setattr__(model.cfg, "chi_channel", saved)
    return hits / max(1, tot)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="E1-ord-margin")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")            # "mps" on the Mac mini
    ap.add_argument("--batch-size", type=int, default=16)  # drop to 4 on the 16GB Mac mini
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    chains = load_taqa(a.n, a.seed)
    n_changes = sum(max(x[1] for x in c["byyear"].values()) for c in chains)
    print(f"TAQA: {len(chains)} questions, {sum(len(c['years']) for c in chains)} (q,year) probes, "
          f"~{n_changes} value-eras", flush=True)

    cfg = ARMS_BY_ID[a.arm].build(EngramConfig(seed=a.seed, batch_size=a.batch_size, lr=3e-4))
    model = EngramE1(cfg, a.device)

    base_acc = evaluate(model, chains, use_chi=False)     # untrained = base model, no memory
    print(f"BASE (no injection) accuracy: {base_acc:.3f}", flush=True)

    train(model, chains, a.steps, cfg, a.seed)

    ei_acc = evaluate(model, chains, use_chi=True)         # our method, clock on
    noclk = evaluate(model, chains, use_chi=False)         # trained, clock OFF (control)
    out = {"arm": a.arm, "n_questions": len(chains), "steps": a.steps,
           "base_no_memory": round(base_acc, 4), "EI_clock_on": round(ei_acc, 4),
           "EI_clock_off_control": round(noclk, 4)}
    Path("reports").mkdir(exist_ok=True)
    Path(f"reports/taqa_{a.arm}_s{a.seed}.json").write_text(json.dumps(out, indent=2))
    print("TAQA RESULT:", json.dumps(out), flush=True)
