"""CounterFact (Meng et al. 2022, ROME) reframed as time-gated supersession + locality.

CounterFact gives (prompt, target_true, target_false) triples where the frozen model has a
STRONG prior for target_true (it is the real fact). We inject target_false as a time-stamped
update that supersedes it, then score everything by log-probability (no generation):

  efficacy   : after the update time, logP(new) > logP(old)   -- the edit took (standard CounterFact efficacy)
  pre_state  : before the update time, logP(old) > logP(new)  -- the clock GATES it (what plain editing cannot do)
  locality   : held-out facts we NEVER injected keep logP(true) > logP(false)  -- no collateral damage (specificity)

This pre-empts "is this just knowledge editing?": we get editing efficacy + specificity AND a
temporal gate on the same standard benchmark.

    python scripts/counterfact_run.py --arm E1-ord-margin --n 200 --hold 200 --steps 1500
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

DAY = 86400.0
W = 60.0 * DAY                 # window
T_UP = W / 2.0                 # single update time
T_BEFORE = W * 0.25
T_AFTER = W * 0.75


def load_counterfact(n, hold, seed):
    # vendored JSONL (portable, no pyarrow on the Spark venv); fall back to parquet where pyarrow exists
    jl = Path(__file__).resolve().parent.parent / "data" / "counterfact.jsonl"
    if jl.exists():
        rows = [json.loads(l) for l in open(jl)]
    else:
        p = hf_hub_download("NeelNanda/counterfact-tracing",
                            "data/train-00000-of-00001-36693f2cad948c42.parquet", repo_type="dataset")
        import pyarrow.parquet as pq
        t = pq.read_table(p, columns=["prompt", "target_true", "target_false"])
        c = {k: t.column(k).to_pylist() for k in ["prompt", "target_true", "target_false"]}
        rows = [{"prompt": c["prompt"][i], "target_true": c["target_true"][i], "target_false": c["target_false"][i]}
                for i in range(t.num_rows)]
    items = [{"prompt": r["prompt"], "old": r["target_true"], "new": r["target_false"]}
             for r in rows if r["target_true"].strip() and r["target_false"].strip()]
    random.Random(seed).shuffle(items)
    return items[:n], items[n:n + hold]     # injected, held-out (locality)


def era(tau):
    return 1 if tau < T_UP else 2


def train(model, items, steps, cfg, seed):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)
    rng = np.random.default_rng(seed)
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        for _ in range(cfg.batch_size):
            it = items[rng.integers(len(items))]
            tau = rng.uniform(0, W)                       # random time either side of the update
            tgt, ver = (it["old"], 1) if tau < T_UP else (it["new"], 2)
            (model.loss(it["prompt"], tgt, tau, ver) / cfg.batch_size).backward()
        if cfg.temporal_margin_lambda > 0:               # margin hinge across the update boundary
            it = items[rng.integers(len(items))]
            mu = cfg.temporal_margin_mu
            m_b = model.margin(it["prompt"], it["new"], it["old"], T_BEFORE, 1)
            m_a = model.margin(it["prompt"], it["new"], it["old"], T_AFTER, 2)
            (cfg.temporal_margin_lambda * (torch.clamp(mu + m_b, min=0.0) + torch.clamp(mu - m_a, min=0.0))).backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        if step % 100 == 0:
            print(f"  step {step}", flush=True)


@torch.no_grad()
def gap(model, prompt, a, b, tau, use_chi, version=None):
    """logP(a) - logP(b) at time tau, with the clock on/off. version defaults to era(tau)."""
    ver = era(tau) if version is None else version
    saved = model.cfg.chi_channel
    object.__setattr__(model.cfg, "chi_channel", use_chi)
    d = model.answer_logprob(prompt, a, tau, version=ver) - model.answer_logprob(prompt, b, tau, version=ver)
    object.__setattr__(model.cfg, "chi_channel", saved)
    return d


@torch.no_grad()
def evaluate(model, injected, held, use_chi):
    eff = np.mean([gap(model, it["prompt"], it["new"], it["old"], T_AFTER, use_chi) > 0 for it in injected])
    pre = np.mean([gap(model, it["prompt"], it["old"], it["new"], T_BEFORE, use_chi) > 0 for it in injected])
    # strict locality: held-out queried at the post-update era (version 2) -- same query the base gets
    loc = np.mean([gap(model, it["prompt"], it["old"], it["new"], T_AFTER, use_chi) > 0 for it in held])
    # fair locality: held-out facts were never updated, so query them at their natural era (version 1)
    loc1 = np.mean([gap(model, it["prompt"], it["old"], it["new"], T_AFTER, use_chi, version=1) > 0 for it in held])
    return round(float(eff), 4), round(float(pre), 4), round(float(loc), 4), round(float(loc1), 4)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="E1-ord-margin")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--hold", type=int, default=200)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--rank", type=int, default=None)   # LoRA-capacity lever for locality
    ap.add_argument("--tag", default="")
    ap.add_argument("--base-model", default=None)       # model-size / cross-family scaling
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    injected, held = load_counterfact(a.n, a.hold, a.seed)
    print(f"CounterFact: inject {len(injected)}, hold-out {len(held)} (locality)", flush=True)

    kw = dict(seed=a.seed, batch_size=a.batch_size, lr=3e-4)
    if a.rank is not None:
        kw["lora_rank"] = a.rank
    if a.base_model:
        kw["base_model"] = a.base_model
    cfg = ARMS_BY_ID[a.arm].build(EngramConfig(**kw))
    model = EngramE1(cfg, a.device)

    b_eff, b_pre, b_loc, b_loc1 = evaluate(model, injected, held, use_chi=False)   # untrained base
    print(f"BASE: efficacy={b_eff} pre_state={b_pre} locality={b_loc} locality_fair={b_loc1}", flush=True)

    train(model, injected, a.steps, cfg, a.seed)

    eff, pre, loc, loc1 = evaluate(model, injected, held, use_chi=True)
    o_eff, o_pre, o_loc, o_loc1 = evaluate(model, injected, held, use_chi=False)   # trained, clock OFF (control)
    vram = round(torch.cuda.max_memory_allocated() / 2**30, 2) if a.device == "cuda" else None
    out = {"arm": a.arm, "base_model": cfg.base_model, "n_inject": len(injected), "n_hold": len(held),
           "steps": a.steps, "lora_rank": cfg.lora_rank, "peak_vram_gib": vram,
           "base": {"efficacy": b_eff, "pre_state": b_pre, "locality": b_loc, "locality_fair": b_loc1},
           "EI_clock_on": {"efficacy": eff, "pre_state": pre, "locality": loc, "locality_fair": loc1},
           "EI_clock_off": {"efficacy": o_eff, "pre_state": o_pre, "locality": o_loc, "locality_fair": o_loc1}}
    tag = f"_{a.tag}" if a.tag else (f"_r{a.rank}" if a.rank else "")
    Path("reports").mkdir(exist_ok=True)
    Path(f"reports/counterfact_{a.arm}{tag}_s{a.seed}.json").write_text(json.dumps(out, indent=2))
    print("COUNTERFACT RESULT:", json.dumps(out), flush=True)
