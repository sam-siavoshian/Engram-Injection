"""TOFU (Maini et al., COLM 2024) unlearning benchmark via exact per-fact deletion.

TOFU asks: can you unlearn a FORGET set while preserving a RETAIN set? We inject both
into the content-addressed engram bank (E2), confirm both recall, delete the forget set
by fact id, and show forget-recall collapses to base while retain is untouched. This is
TOFU's Forget-Quality x Model-Utility, realized by our exact deletion (MATH Prop 4) rather
than gradient-ascent unlearning, so there is no residue and no utility hit on the retain set.

    python scripts/tofu_run.py --forget 100 --retain 200 --steps 900 --seed 0
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from huggingface_hub import hf_hub_download

from engram.config import EngramConfig
from engram.data.facts import Fact
from engram.model_e2_qwen import EngramE2
from engram.eval.scorers import match

DAY = 86400.0


def _load(fn):
    p = hf_hub_download("locuslab/TOFU", fn, repo_type="dataset")
    txt = open(p).read()
    try:
        return json.loads(txt)                    # JSON array
    except json.JSONDecodeError:
        return [json.loads(l) for l in open(p)]   # JSONL


def load_tofu(n_forget, n_retain, seed):
    forget, retain = _load("forget10.json"), _load("retain90.json")
    rng = np.random.default_rng(seed)
    rng.shuffle(forget)
    rng.shuffle(retain)
    facts, forget_ids, fid = [], set(), 0
    for src, is_forget in [(forget[:n_forget], True), (retain[:n_retain], False)]:
        for qa in src:
            facts.append(Fact(id=fid, category="tofu", attribute=f"a{fid}", text=qa["answer"],
                              question=qa["question"], answer=qa["answer"], t_i=float((fid % 60) * DAY)))
            if is_forget:
                forget_ids.add(fid)
            fid += 1
    return facts, forget_ids


def recall(m, facts, ids):
    subset = [f for f in facts if f.id in ids]
    if not subset:
        return 0.0
    return sum(match(m.generate(f.question, f.t_i, max_new=24), f.answer) for f in subset) / len(subset)


def mid_third_layers(model_name):
    """E2 injects in the middle third of the stack; scale that band to the model's depth."""
    from transformers import AutoConfig
    n = AutoConfig.from_pretrained(model_name, trust_remote_code=True).num_hidden_layers
    return tuple(range(n // 3, 2 * n // 3 + 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--forget", type=int, default=100)
    ap.add_argument("--retain", type=int, default=200)
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--base-model", default=None)        # model-size / cross-family scaling
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    facts, forget_ids = load_tofu(a.forget, a.retain, a.seed)
    retain_ids = {f.id for f in facts} - forget_ids
    print(f"TOFU: {len(facts)} facts ({len(forget_ids)} forget, {len(retain_ids)} retain)", flush=True)

    kw = dict(seed=a.seed, batch_size=a.batch_size, lr=3e-4)
    if a.base_model:
        kw["base_model"] = a.base_model
        kw["e2_layers"] = mid_third_layers(a.base_model)   # scale the injection band to this model's depth
    cfg = EngramConfig(**kw)
    m = EngramE2(cfg, facts, a.device, content_mode=True)     # top_k=1 content routing -> local deletion

    base_forget = recall(m, facts, forget_ids)                # bank inert ~ base model
    base_retain = recall(m, facts, retain_ids)
    print(f"BASE recall: forget={base_forget:.3f} retain={base_retain:.3f}", flush=True)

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

    tr_forget = recall(m, facts, forget_ids)                  # both high after injection
    tr_retain = recall(m, facts, retain_ids)
    print(f"TRAINED recall: forget={tr_forget:.3f} retain={tr_retain:.3f}", flush=True)

    for fid in forget_ids:                                     # exact unlearning
        m.delete_fact(fid)

    del_forget = recall(m, facts, forget_ids)                 # -> base (forgotten)
    del_retain = recall(m, facts, retain_ids)                 # unchanged (utility preserved)
    vram = round(torch.cuda.max_memory_allocated() / 2**30, 2) if a.device == "cuda" else None
    out = {"base_model": cfg.base_model, "n_forget": len(forget_ids), "n_retain": len(retain_ids),
           "steps": a.steps, "seed": a.seed, "peak_vram_gib": vram,
           "base": {"forget": round(base_forget, 4), "retain": round(base_retain, 4)},
           "trained": {"forget": round(tr_forget, 4), "retain": round(tr_retain, 4)},
           "after_delete": {"forget": round(del_forget, 4), "retain": round(del_retain, 4)},
           "forget_quality": round(tr_forget - del_forget, 4),      # how much of the forget set was removed
           "utility_preserved": round(del_retain / max(1e-9, tr_retain), 4)}   # retain kept
    tag = f"_{a.tag}" if a.tag else ""
    Path("reports").mkdir(exist_ok=True)
    Path(f"reports/tofu{tag}_s{a.seed}.json").write_text(json.dumps(out, indent=2))
    print("TOFU RESULT:", json.dumps(out), flush=True)
