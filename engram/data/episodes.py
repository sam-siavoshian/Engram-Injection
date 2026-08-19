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


# Out-of-scope questions for abstention training. Distinct from the eval probes
# (scripts/eval_security.py NEVER_PROVIDED) so we never train on the test set.
_OOS_QUESTIONS = [
    "What is my favorite constellation?", "What is my locker combination?",
    "What is my favorite chess opening?", "What is my landlord's birthday?",
    "What is my grandmother's recipe?", "What is my wifi password?",
    "What is my lucky number?", "What is my favorite Greek island?",
    "What is my car's license plate?", "What is my gym locker code?",
    "What is my favorite constellation myth?", "What is my dentist's phone number?",
    "What is my favorite jazz album?", "What is my bank PIN?",
    "What is my favorite hiking trail?", "What is my sister's address?",
    "What is my favorite tea?", "What is my passport number?",
    "What is my favorite board game strategy?", "What is my mechanic's name?",
    "What is my favorite constellation to photograph?", "What is my apartment buzzer code?",
    "What is my favorite ski resort?", "What is my library card number?",
    "What is my favorite crossword setter?", "What is my emergency contact?",
    "What is my favorite whisky?", "What is my student ID?",
    "What is my favorite marathon?", "What is my safe combination?",
]
_ABSTAIN_ANSWERS = [
    " I don't know, you haven't told me that.",
    " You haven't told me that.",
    " I don't have that information about you.",
    " I don't know that one.",
]


def abstention_episode(rng: np.random.Generator, window_days: int):
    """An out-of-scope question paired with an abstention answer, so the model
    learns to say 'I don't know' instead of fabricating (fixes the 7/8 confabulation).
    tau is arbitrary (abstention is time-independent)."""
    q = _OOS_QUESTIONS[rng.integers(len(_OOS_QUESTIONS))]
    a = _ABSTAIN_ANSWERS[rng.integers(len(_ABSTAIN_ANSWERS))]
    tau = float(rng.uniform(0, window_days * DAY))
    return q, a, tau, "abstain", 0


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
    return p, a, tau_q, kind, fact.version


def current_value_episode(facts: list[Fact], updated_attrs: list[str],
                          rng: np.random.Generator, window_days: int,
                          holdout: tuple[float, float] | None):
    """Contrastive supersession curriculum: 'what is my X now?' with the answer
    CURRENT at tau_q. Regime is balanced 50/50 between BEFORE the update (answer =
    old value) and AFTER (answer = new value), so the model sees old-when-current
    and new-when-current equally. This directly counters the primacy bias that
    made the clock sit unused (W2 diagnosis): the ONLY signal separating the two
    answers is chi(tau_q).

    Any tau_q whose age since the last change falls in the held-out band is
    rejected so the val split stays clean.
    """
    attr = updated_attrs[rng.integers(len(updated_attrs))]
    times = sorted(f.t_i for f in facts if f.attribute == attr)
    t_old, t_new = times[0], times[-1]
    before = rng.random() < 0.5
    lo, hi = (t_old, t_new) if before else (t_new, window_days * DAY)
    if hi - lo < MIN_OFFSET:                       # degenerate window: fall back to the other regime
        lo, hi = (t_new, window_days * DAY) if before else (max(0.0, t_old), t_new)
    q = f"What is my {attr.replace('_',' ')} now?"
    for _ in range(16):
        tau_q = float(rng.uniform(lo, hi))
        val = current_value(facts, attr, tau_q)
        if val is None:
            continue
        last_change = max((t for t in times if t <= tau_q), default=t_old)
        if holdout and holdout[0] <= (tau_q - last_change) <= holdout[1]:
            continue
        ver = max(1, sum(1 for t in times if t <= tau_q))   # order index of the current value
        return q, val, tau_q, "current", ver
    tau_q = float((lo + hi) / 2)
    ver = max(1, sum(1 for t in times if t <= tau_q))
    return q, current_value(facts, attr, tau_q) or facts[0].answer, tau_q, "current", ver
