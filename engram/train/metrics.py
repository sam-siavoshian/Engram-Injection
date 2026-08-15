"""Append-only JSONL metrics + alpha-gate introspection (ENGINEERING 6)."""
from __future__ import annotations

import json
import time

import torch


def alpha_norms(model) -> dict:
    """Per-layer chrono-gate norm. The series causal knob; watch it wake up."""
    norms = {}
    inj = getattr(getattr(model, "qt", model), "chrono_injectors", None)
    if inj is None:
        return {"alpha_mean": 0.0}
    vals = []
    for li, m in inj.items():
        n = float(m.alpha.detach().norm().cpu())
        norms[f"alpha_{li}"] = n
        vals.append(n)
    norms["alpha_mean"] = sum(vals) / len(vals) if vals else 0.0
    return norms


class MetricLog:
    def __init__(self, path: str):
        self.path = path
        self.t0 = time.time()

    def write(self, **kw):
        kw.setdefault("wall_s", round(time.time() - self.t0, 2))
        if torch.cuda.is_available():
            kw.setdefault("gpu_mem_gb", round(torch.cuda.max_memory_allocated() / 2**30, 3))
        with open(self.path, "a") as f:
            f.write(json.dumps(kw) + "\n")
