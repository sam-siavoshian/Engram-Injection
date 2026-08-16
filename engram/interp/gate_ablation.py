"""Interpretability probes (series signature; PROPOSAL 9, MATH Prop 2).

Causal tests you run on a trained E1 checkpoint:
  - alpha_zero: force every chrono gate to zero at eval. If the clock-shift
    behavior collapses to A1-level, the channel is causally responsible.
  - chi_knockout: zero specific chi dims (e.g. the day-scale sin/cos) before
    injection. Predict day-band temporal behavior breaks, week-band survives.

Both are context managers that restore the model on exit.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch

from ..chrono import TIMESCALES

N_SCALES = len(TIMESCALES)


def chi_dims_for_scale(seconds: int) -> tuple[int, int]:
    """Indices of (sin, cos) for the timescale nearest `seconds` in the 31-vec."""
    k = min(range(N_SCALES), key=lambda i: abs(TIMESCALES[i] - seconds))
    return k, N_SCALES + k          # sin at k, cos at N_SCALES+k


@contextmanager
def alpha_zero(model):
    """Force all chrono-injector alpha gates to zero (kills the channel's effect)."""
    inj = model.qt.chrono_injectors
    saved = {li: m.alpha.detach().clone() for li, m in inj.items()}
    try:
        with torch.no_grad():
            for m in inj.values():
                m.alpha.zero_()
        yield
    finally:
        with torch.no_grad():
            for li, m in inj.items():
                m.alpha.copy_(saved[li])


@contextmanager
def chi_knockout(model, dims: tuple[int, ...]):
    """Zero given chi dims at the source, so no layer sees them."""
    chrono = model.qt.chrono
    orig = chrono.forward
    mask = torch.ones(2 * N_SCALES + 1)
    for d in dims:
        mask[d] = 0.0

    def patched(tau):
        out = orig(tau)
        return out * mask.to(out.device, out.dtype)

    try:
        chrono.forward = patched
        yield
    finally:
        chrono.forward = orig
