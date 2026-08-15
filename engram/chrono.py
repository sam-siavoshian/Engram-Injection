"""Canonical chronometric encoding for the series (single source of truth).

The torch encoder in model/qwen_time.py (_Chronometric) must match this
numerically; tests/test_chrono.py asserts it. Everything in the data and
eval layers imports timescales and encode from here so the encoding can
never fork between arms.

    chi(tau) = [ sin(tau/T_k), cos(tau/T_k) for k in scales ]  ++  [log1p(tau)]

15 timescales -> 31 dims. No 2*pi factor (v15 convention): the period of
scale k is 2*pi*T_k seconds.
"""
from __future__ import annotations

import numpy as np

# v15 timescales, seconds. Identical to model/qwen_time.py V15_TIMESCALES.
TIMESCALES: tuple[int, ...] = (
    2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096, 16384, 65536, 86400, 604800
)
CHI_DIM = 2 * len(TIMESCALES) + 1  # 31
DAY = 86400.0
WEEK = 604800.0

_SCALES = np.asarray(TIMESCALES, dtype=np.float64)


def encode(tau) -> np.ndarray:
    """chi(tau). Accepts scalar or 1-D array. Returns (..., 31) float64."""
    tau = np.atleast_1d(np.asarray(tau, dtype=np.float64))
    x = tau[:, None] / _SCALES
    out = np.concatenate([np.sin(x), np.cos(x), np.log1p(tau)[:, None]], axis=1)
    return out[0] if out.shape[0] == 1 else out


def age_phase(tau_q, t_i, k: int) -> tuple[float, float]:
    """(sin, cos) of the age at timescale k. Bilinear in (chi_k(tau_q), chi_k(t_i)).

    This is the closed form the network must learn (MATH Prop 1). Used by the
    interpretability probes and the equivariance test, never fed to the model.
    """
    d = (np.asarray(tau_q, float) - np.asarray(t_i, float)) / TIMESCALES[k]
    return np.sin(d), np.cos(d)
