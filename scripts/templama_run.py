"""TempLAMA (Dhingra et al. 2022, "Time-Aware LMs as Temporal Knowledge Bases").

Real Wikidata facts of the form "<subject> <relation> _X_." whose object changes by
year (2010-2020). We inject each query's time-scoped values into the adapter weights
(winner config: memory-order + margin) and ask for the value at year Y with the clock
set to Y. Metric: current-value accuracy by year, alias-aware exact match (no judge).

The base 3B already knows many of these facts, but only its *static* answer (usually the
most-frequent one). So the decisive metric is accuracy on NON-DEFAULT years, where the
time-correct value differs from that static default. That is precisely what a clock buys.

    python scripts/templama_run.py --arm E1-ord-margin --n 150 --steps 1500 --device cuda
"""
import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from huggingface_hub import hf_hub_download

from engram.config import EngramConfig, ARMS_BY_ID
from engram.model_e1 import EngramE1

YEAR = 365.25 * 86400.0
Y0 = 2010


def ty(year):
    return (int(year) - Y0) * YEAR


def _norm(s):
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def _canon(ans_obj):
    """Canonical primary value + full alias set for one TempLAMA answer entry."""
    orig = ans_obj.get("original_name") or ans_obj.get("name") or [""]
    canon = orig[0]
    aliases = set(ans_obj.get("name", [])) | set(orig)
    return canon, {_norm(a) for a in aliases if a}


def _to_prompt(q):
    """Turn a TempLAMA cloze into a prompt whose blank lands at the END (answer appended there).
    ~25% of queries put _X_ at the start ("_X_ is the head of X."); reformat those to "The head of X is"."""
    q = q.strip()
    head = q.split("_X_")[0].strip()
    if head:                                     # blank at end: "X plays for _X_." -> "X plays for"
        return head
    body = q[q.index("_X_") + 3:].strip()        # blank at start: "is the head of the government of Iran."
    if body.startswith("is "):
        rest = body[3:].rstrip(". ").strip()     # "the head of the government of Iran"
        if rest:
            return rest[:1].upper() + rest[1:] + " is"
    return ""                                     # skip anything we cannot cleanly reformat


def load_templama(n, seed, split):
    p = hf_hub_download("Yova/templama", f"{split}_with_aliases.json", repo_type="dataset")
    rows = [json.loads(l) for l in open(p)]
    byq = defaultdict(dict)          # query -> {year: (canon, aliasset)}
    for r in rows:
        if not r.get("answer"):
            continue
        canon, aliases = _canon(r["answer"][0])
        byq[r["query"]][int(r["date"])] = (canon, aliases)
    chains = []
    for q, yrs in byq.items():
        years = sorted(yrs)
        if len(years) < 2:
            continue
        ver, last, byyear = 0, None, {}
        for y in years:
            canon, aliases = yrs[y]
            if canon != last:
                ver += 1
                last = canon
            byyear[y] = (canon, ver, aliases)
        if max(x[1] for x in byyear.values()) < 2:   # require >= 1 real change
            continue
        # default = most-frequent value across years = what a static (clockless) model would say
        default = _norm(Counter(v[0] for v in byyear.values()).most_common(1)[0][0])
        prompt = _to_prompt(q)                         # blank must land at the END of the prompt
        if not prompt:
            continue
        chains.append({"q": prompt, "byyear": byyear, "years": years, "default": default})
    random.Random(seed).shuffle(chains)
    return chains[:n]


def _hit(out, aliases):
    o = _norm(out)
    return any(a and a in o for a in aliases)


def train(model, chains, steps, cfg, seed):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)
    rng = np.random.default_rng(seed)
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        for _ in range(cfg.batch_size):
            ch = chains[rng.integers(len(chains))]
            y = ch["years"][rng.integers(len(ch["years"]))]
            canon, ver, _ = ch["byyear"][y]
            (model.loss(ch["q"], " " + canon, ty(y), ver) / cfg.batch_size).backward()
        if cfg.temporal_margin_lambda > 0:            # margin hinge across one real change
            for _ in range(3):
                ch = chains[rng.integers(len(chains))]
                ys = ch["years"]
                cut = [ys[i] for i in range(1, len(ys)) if ch["byyear"][ys[i]][0] != ch["byyear"][ys[i - 1]][0]]
                if not cut:
                    continue
                yc = cut[rng.integers(len(cut))]
                new_v, new_ver, _ = ch["byyear"][yc]
                yb = ys[ys.index(yc) - 1]
                old_v, old_ver, _ = ch["byyear"][yb]
                mu = cfg.temporal_margin_mu
                m_b = model.margin(ch["q"], " " + new_v, " " + old_v, ty(yb), old_ver)
                m_a = model.margin(ch["q"], " " + new_v, " " + old_v, ty(yc), new_ver)
                (cfg.temporal_margin_lambda * (torch.clamp(mu + m_b, min=0.0) + torch.clamp(mu - m_a, min=0.0))).backward()
                break
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        if step % 100 == 0:
            print(f"  step {step}", flush=True)


@torch.no_grad()
def evaluate(model, chains, use_chi):
    """Return (overall_acc, nondefault_acc): overall over all (q,year), and the subset
    where the correct value differs from the base model's static default."""
    saved = model.cfg.chi_channel
    object.__setattr__(model.cfg, "chi_channel", use_chi)
    hits = tot = nd_hits = nd_tot = 0
    for ch in chains:
        for y in ch["years"]:
            canon, ver, aliases = ch["byyear"][y]
            out = model.generate(ch["q"], ty(y), max_new=12, version=ver)
            h = _hit(out, aliases)
            hits += h
            tot += 1
            if _norm(canon) != ch["default"]:          # non-default year: clock must override the static answer
                nd_hits += h
                nd_tot += 1
    object.__setattr__(model.cfg, "chi_channel", saved)
    return hits / max(1, tot), nd_hits / max(1, nd_tot)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="E1-ord-margin")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="val")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=16)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    chains = load_templama(a.n, a.seed, a.split)
    probes = sum(len(c["years"]) for c in chains)
    nd = sum(1 for c in chains for y in c["years"] if _norm(c["byyear"][y][0]) != c["default"])
    print(f"TempLAMA[{a.split}]: {len(chains)} queries, {probes} (q,year) probes, {nd} non-default", flush=True)

    cfg = ARMS_BY_ID[a.arm].build(EngramConfig(seed=a.seed, batch_size=a.batch_size, lr=3e-4))
    model = EngramE1(cfg, a.device)

    b_all, b_nd = evaluate(model, chains, use_chi=False)
    print(f"BASE (no injection): overall={b_all:.3f} non_default={b_nd:.3f}", flush=True)

    train(model, chains, a.steps, cfg, a.seed)

    e_all, e_nd = evaluate(model, chains, use_chi=True)
    o_all, o_nd = evaluate(model, chains, use_chi=False)
    out = {"arm": a.arm, "split": a.split, "n_queries": len(chains), "probes": probes, "steps": a.steps,
           "base_overall": round(b_all, 4), "base_nondefault": round(b_nd, 4),
           "EI_clock_on_overall": round(e_all, 4), "EI_clock_on_nondefault": round(e_nd, 4),
           "EI_clock_off_overall": round(o_all, 4), "EI_clock_off_nondefault": round(o_nd, 4)}
    Path("reports").mkdir(exist_ok=True)
    Path(f"reports/templama_{a.arm}_{a.split}_s{a.seed}.json").write_text(json.dumps(out, indent=2))
    print("TEMPLAMA RESULT:", json.dumps(out), flush=True)
