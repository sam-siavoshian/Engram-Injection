"""Training episodes: offset sampler + renderers (PROPOSAL 4.1).

An episode is (prompt, answer, tau_q). The fact's timestamp t_i never enters
the text; it binds through chi(tau_q), applied by the trainer. The offset
sampler excludes the held-out band so the val split is a real temporal
train/test split (BENCHMARKS mechanism 1).
"""
from __future__ import annotations

import numpy as np

from .facts import Fact, DAY, current_value

MIN_OFFSET = 60.0  # never query a fact younger than a minute


def sample_offset(t_i: float, rng: np.random.Generator, window_days: int,
                  holdout: tuple[float, float] | None) -> float:
    """Draw a query time tau_q > t_i, log-spaced in offset, excluding the holdout band."""
    hi = window_days * DAY - t_i
    if hi <= MIN_OFFSET:
        return t_i + MIN_OFFSET
    for _ in range(32):
        u = rng.uniform(np.log(MIN_OFFSET), np.log(hi))
        off = float(np.exp(u))
        if holdout and holdout[0] <= off <= holdout[1]:
            continue
        return t_i + off
    return t_i + MIN_OFFSET


def in_holdout(tau_q: float, t_i: float, holdout: tuple[float, float]) -> bool:
    return holdout[0] <= (tau_q - t_i) <= holdout[1]


def render_recall(fact: Fact) -> tuple[str, str]:
    """Plain recall. Answer depends on the fact, not its age."""
    return fact.question, fact.answer


def render_temporal(fact: Fact, tau_q: float, rng: np.random.Generator) -> tuple[str, str]:
    """Age-phrased recall. Answer references how long ago, grounded by chi(tau_q)."""
    age_days = max(0.0, (tau_q - fact.t_i) / DAY)
    if age_days < 1.5:
        rel = "earlier today" if age_days < 0.5 else "yesterday"
    elif age_days < 10:
        rel = f"about {round(age_days)} days ago"
    else:
        rel = f"about {round(age_days / 7)} weeks ago"
    subj = fact.attribute.replace("_", " ")
    return f"Roughly when did I tell you about my {subj}?", rel


def sample_episode(fact: Fact, rng: np.random.Generator, window_days: int,
                   holdout: tuple[float, float] | None, temporal_p: float = 0.4):
    """Return (prompt, answer, tau_q, kind). Trainer drives chi(tau_q)."""
    tau_q = sample_offset(fact.t_i, rng, window_days, holdout)
    if rng.random() < temporal_p:
        p, a = render_temporal(fact, tau_q, rng)
        kind = "temporal"
    else:
        p, a = render_recall(fact)
        kind = "recall"
    return p, a, tau_q, kind


def current_value_episode(facts: list[Fact], updated_attrs: list[str],
                          rng: np.random.Generator, window_days: int,
                          holdout: tuple[float, float] | None):
    """Supersession-aware episode: 'what is my X now?' with the answer that was
    CURRENT at tau_q. This is the supervision that teaches the clock to
    disambiguate updated values (without it the signal is contradictory).

    tau_q is drawn to straddle the update time, and any tau_q whose age since the
    last change falls in the held-out band is rejected so the val split stays clean.
    """
    attr = updated_attrs[rng.integers(len(updated_attrs))]
    times = sorted(f.t_i for f in facts if f.attribute == attr)
    lo = max(0.0, times[0] - 1 * DAY)
    for _ in range(16):
        tau_q = float(rng.uniform(lo, window_days * DAY))
        val = current_value(facts, attr, tau_q)
        if val is None:
            continue
        # keep the val split honest: reject if age since the change is in the holdout band
        last_change = max((t for t in times if t <= tau_q), default=times[0])
        if holdout and holdout[0] <= (tau_q - last_change) <= holdout[1]:
            continue
        return f"What is my {attr.replace('_',' ')} now?", val, tau_q, "current"
    return f"What is my {attr.replace('_',' ')} now?", current_value(facts, attr, tau_q), tau_q, "current"
