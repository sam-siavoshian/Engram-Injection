"""Eval harness: recall + the temporal metrics that isolate the clock.

Focus on the probes that discriminate E1 from A1 (BENCHMARKS Part C):
  - recall@N (facts live in weights)
  - clock-shift: query an updated fact before vs after its update; a clock-reader
    returns OLD before and NEW after. Reported as prior-accuracy and flip-rate.
  - T-ORD: before/after ordering, bucketed by gap size (the gap-curve figure).

List-retrieval families (T-REL/T-AGE) are noisy under free generation; scored
loosely and flagged. build() is deterministic from the arm's config.
"""
from __future__ import annotations

import numpy as np
import torch

from ..config import EngramConfig
from ..data.facts import build_persona_facts, DAY
from ..model_e1 import EngramE1
from ..train import checkpoint
from .scorers import match


def _facts(cfg):
    return build_persona_facts(cfg.seed, cfg.window_days, cfg.n_update_pairs, cfg.n_stable_pref)


def load_arm(cfg: EngramConfig, run_dir: str, device="cuda") -> EngramE1:
    m = EngramE1(cfg, device)
    ck = checkpoint.latest(run_dir)
    checkpoint.load(ck, m, torch.optim.AdamW([p for p in m.parameters() if p.requires_grad]), device)
    return m


def eval_recall(m: EngramE1, cfg: EngramConfig) -> float:
    facts = _facts(cfg)
    hits = 0
    for f in facts:
        tau = min(cfg.window_days * DAY, f.t_i + 3 * DAY)
        hits += match(m.generate(f.question, tau, version=f.version), f.answer)
    return hits / len(facts)


def eval_clock_shift(m: EngramE1, cfg: EngramConfig) -> dict:
    """The channel-isolating metric. Per update pair: answer before and after the
    update time. Returns per-pair booleans so a paired bootstrap can run later."""
    facts = _facts(cfg)
    pairs = [(facts[f.conflicts_with], f) for f in facts if f.conflicts_with is not None]
    prior_ok, cur_ok, flip, changed = [], [], [], []
    for old, new in pairs:
        t_before = (old.t_i + new.t_i) / 2
        t_after = min(cfg.window_days * DAY, new.t_i + 3 * DAY)
        a_before = m.generate(new.question, t_before)
        a_after = m.generate(new.question, t_after)
        prior_ok.append(match(a_before, old.answer))       # before update -> OLD
        cur_ok.append(match(a_after, new.answer))           # after update -> NEW
        flip.append(match(a_before, old.answer) and match(a_after, new.answer))  # both correct
        changed.append(not match(a_before, a_after))        # clock-sensitivity: did the answer move
    n = len(pairs)
    return {"n_pairs": n,
            "prior_acc": sum(prior_ok) / n, "current_acc": sum(cur_ok) / n,
            "flip_acc": sum(flip) / n,
            "sensitivity": sum(changed) / n,   # A1 is 0 by construction (no tau input)
            "_prior": prior_ok, "_flip": flip, "_changed": changed}


def eval_clock_shift_ll(m: EngramE1, cfg: EngramConfig) -> dict:
    """Likelihood-based clock test (clean, deterministic). Per update pair, the
    preference margin logP(new) - logP(old) at before-time and after-time.

    delta = margin_after - margin_before. A clock-reader has delta > 0 (time
    pushes preference toward the newer value). A1 ignores tau, so delta == 0
    exactly, per pair. Returns per-pair deltas for a paired bootstrap.
    """
    facts = _facts(cfg)
    pairs = [(facts[f.conflicts_with], f) for f in facts if f.conflicts_with is not None]
    deltas, prefers_new_after, prefers_old_before = [], [], []
    for old, new in pairs:
        q = new.question
        t_before = (old.t_i + new.t_i) / 2
        t_after = min(cfg.window_days * DAY, new.t_i + 3 * DAY)
        # Query at the era-count valid by tau (how many versions exist so far),
        # matching how the current-value curriculum conditioned the query. Both
        # candidates are scored at the SAME query version, so the margin measures
        # "which value is current in this era" rather than each value's own tag.
        times = (old.t_i, new.t_i)
        qv_before = max(1, sum(1 for t in times if t <= t_before))
        qv_after = max(1, sum(1 for t in times if t <= t_after))
        m_before = (m.answer_logprob(q, new.answer, t_before, version=qv_before)
                    - m.answer_logprob(q, old.answer, t_before, version=qv_before))
        m_after = (m.answer_logprob(q, new.answer, t_after, version=qv_after)
                   - m.answer_logprob(q, old.answer, t_after, version=qv_after))
        deltas.append(m_after - m_before)
        prefers_new_after.append(m_after > 0)
        prefers_old_before.append(m_before < 0)
    n = len(pairs)
    return {"n_pairs": n,
            "mean_delta": float(np.mean(deltas)),
            "frac_delta_pos": float(np.mean([d > 0 for d in deltas])),
            "prefers_new_after": float(np.mean(prefers_new_after)),
            "prefers_old_before": float(np.mean(prefers_old_before)),
            "_deltas": [float(d) for d in deltas]}


def eval_ordering(m: EngramE1, cfg: EngramConfig, n_q: int = 40) -> dict:
    """T-ORD before/after, bucketed by gap size (the gap-curve)."""
    facts = _facts(cfg)
    rng = np.random.default_rng(cfg.seed + 7)
    buckets = {"<1d": [], "1-7d": [], "7-30d": [], ">30d": []}
    for _ in range(n_q):
        a, b = facts[rng.integers(len(facts))], facts[rng.integers(len(facts))]
        if a.id == b.id:
            continue
        q = f"Did '{a.answer}' happen before or after '{b.answer}'?"
        gold = "before" if a.t_i < b.t_i else "after"
        pred = m.generate(q, cfg.window_days * DAY, max_new=6)
        ok = match(pred, gold) and not match(pred, "before" if gold == "after" else "after")
        gap = abs(a.t_i - b.t_i) / DAY
        key = "<1d" if gap < 1 else "1-7d" if gap < 7 else "7-30d" if gap < 30 else ">30d"
        buckets[key].append(ok)
    return {k: (round(sum(v) / len(v), 3) if v else None, len(v)) for k, v in buckets.items()}


def paired_bootstrap_delta(e1_flags: list[bool], a1_flags: list[bool],
                           iters: int = 5000, seed: int = 0) -> dict:
    """Bootstrap CI on the E1-A1 difference in a per-pair boolean metric."""
    rng = np.random.default_rng(seed)
    e = np.array(e1_flags, float)
    a = np.array(a1_flags, float)
    n = len(e)
    deltas = []
    for _ in range(iters):
        idx = rng.integers(0, n, n)
        deltas.append(e[idx].mean() - a[idx].mean())
    deltas = np.sort(deltas)
    return {"delta": float(e.mean() - a.mean()),
            "ci95": [float(deltas[int(0.025 * iters)]), float(deltas[int(0.975 * iters)])],
            "p_gt0": float((deltas > 0).mean())}
