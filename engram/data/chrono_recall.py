"""ChronoRecall-125: the temporal-understanding eval (BENCHMARKS Part C).

Five families x 25 questions. Every query is timestamp-free text; the harness
sets chi(tau_now). Every gold is computed from the fact DB, so scoring is
programmatic. Items are dicts:

    {family, question, tau_now, gold, meta}

Families: T-ABS absolute, T-REL relative age, T-ORD ordering, T-CONF recency
conflict, T-AGE age band. build() is deterministic from seed.
"""
from __future__ import annotations

import numpy as np

from .facts import Fact, DAY, current_value

WINDOW = 180 * DAY


def _day_index(t: float) -> int:
    return int(t // DAY)


def build_chrono_recall(facts: list[Fact], seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(1000 + seed)
    items: list[dict] = []
    events = [f for f in facts if f.category == "event"]
    updated = [f for f in facts if f.conflicts_with is not None]  # newer of an update pair

    # T-ABS (25): when did event happen. gold = day index; graded scoring later.
    for f in rng.choice(events, size=25, replace=False):
        items.append({
            "family": "T-ABS",
            "question": f"On roughly what day did {f.answer} happen?",
            "tau_now": WINDOW,
            "gold": {"day": _day_index(f.t_i)},
            "meta": {"fact_id": int(f.id)},
        })

    # T-REL (25): as of tau_now, what did I mention ~D days ago. gold = facts in band.
    for _ in range(25):
        anchor = facts[rng.integers(len(facts))]
        band_days = float(rng.choice([1, 2, 3, 7, 14]))
        tau_now = min(WINDOW, anchor.t_i + band_days * DAY)
        lo, hi = tau_now - (band_days + 0.5) * DAY, tau_now - (band_days - 0.5) * DAY
        gold_ids = [int(g.id) for g in facts if lo <= g.t_i <= hi]
        items.append({
            "family": "T-REL",
            "question": f"What did I tell you about roughly {int(band_days)} day(s) ago?",
            "tau_now": float(tau_now),
            "gold": {"fact_ids": gold_ids},
            "meta": {"band_days": band_days},
        })

    # T-ORD (25): did A happen before or after B. gold = sign, stratified by gap.
    for _ in range(25):
        a, b = facts[rng.integers(len(facts))], facts[rng.integers(len(facts))]
        if a.id == b.id:
            continue
        gap = abs(a.t_i - b.t_i)
        items.append({
            "family": "T-ORD",
            "question": f"Did '{a.answer}' happen before or after '{b.answer}'?",
            "tau_now": WINDOW,
            "gold": {"label": "before" if a.t_i < b.t_i else "after"},
            "meta": {"gap_days": round(gap / DAY, 2), "a": int(a.id), "b": int(b.id)},
        })

    # T-CONF (25): current value AND prior value for updated attributes.
    for f in updated:
        old = facts[f.conflicts_with]
        tau_now = min(WINDOW, f.t_i + 3 * DAY)
        items.append({
            "family": "T-CONF",
            "question": f"What is my {f.attribute.replace('_',' ')} now?",
            "tau_now": float(tau_now),
            "gold": {"answer": current_value(facts, f.attribute, tau_now)},
            "meta": {"kind": "current", "attribute": f.attribute},
        })
        items.append({
            "family": "T-CONF",
            "question": f"What was my {f.attribute.replace('_',' ')} before that?",
            "tau_now": float(tau_now),
            "gold": {"answer": old.answer},
            "meta": {"kind": "prior", "attribute": f.attribute},
        })
    # pad T-CONF to 25 with recency probes on stable prefs
    prefs = [f for f in facts if f.category == "preference" and f.conflicts_with is None
             and not f.superseded]
    while sum(1 for it in items if it["family"] == "T-CONF") < 25:
        f = prefs[rng.integers(len(prefs))]
        tau_now = min(WINDOW, f.t_i + 5 * DAY)
        items.append({
            "family": "T-CONF",
            "question": f"What is my {f.attribute.replace('_',' ')} now?",
            "tau_now": float(tau_now),
            "gold": {"answer": current_value(facts, f.attribute, tau_now)},
            "meta": {"kind": "current", "attribute": f.attribute},
        })

    # T-AGE (25): as of tau_now, what did we discuss last week (7..14 days ago).
    for _ in range(25):
        pivot = facts[rng.integers(len(facts))]
        tau_now = min(WINDOW, pivot.t_i + 12 * DAY)
        lo, hi = tau_now - 14 * DAY, tau_now - 7 * DAY
        gold_ids = [int(g.id) for g in facts if lo <= g.t_i <= hi]
        items.append({
            "family": "T-AGE",
            "question": "What did we discuss last week?",
            "tau_now": float(tau_now),
            "gold": {"fact_ids": gold_ids},
            "meta": {"window": "7-14d"},
        })

    return items


def summary(items: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for it in items:
        out[it["family"]] = out.get(it["family"], 0) + 1
    return out
