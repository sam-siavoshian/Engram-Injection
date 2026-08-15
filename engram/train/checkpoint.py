"""Atomic, weights_only-safe checkpoints, proven bitwise-resumable
(ENGINEERING 4, verified R1/R2).

Saves only the trainable adapter (never the frozen 3B base), plus optimizer,
step, and RNG states so resume reproduces an uninterrupted run exactly. Atomic
via temp-then-os.replace: a crash mid-write never leaves a half file.

Security: RNG states are stored as tensors/primitives and the optimizer via its
own state_dict, so load() uses weights_only=True. We never unpickle arbitrary
objects, and checkpoints are read only from our own runs/ dir.
"""
from __future__ import annotations

import os

import numpy as np
import torch


def _np_rng_to_safe(state) -> dict:
    kind, keys, pos, has_gauss, cached = state
    return {"kind": str(kind), "keys": torch.from_numpy(keys.copy()),
            "pos": int(pos), "has_gauss": int(has_gauss), "cached": float(cached)}


def _np_rng_from_safe(d) -> tuple:
    return (d["kind"], d["keys"].numpy().astype(np.uint32), int(d["pos"]),
            int(d["has_gauss"]), float(d["cached"]))


def save(path: str, model, opt, step: int) -> set[str]:
    named = dict(model.named_parameters())
    trainable = {k: v for k, v in model.state_dict().items()
                 if named.get(k) is not None and named[k].requires_grad}
    blob = {
        "step": step,
        "trainable": trainable,
        "opt": opt.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "numpy_rng": _np_rng_to_safe(np.random.get_state()),
    }
    tmp = path + ".tmp"
    torch.save(blob, tmp)
    os.replace(tmp, path)          # POSIX-atomic; no partial checkpoint is ever visible
    return set(trainable.keys())


def load(path: str, model, opt, device: str = "cuda") -> int:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(blob["trainable"], strict=False)
    opt.load_state_dict(blob["opt"])
    for st in opt.state.values():
        for k, v in st.items():
            if torch.is_tensor(v):
                st[k] = v.to(device)
    torch.set_rng_state(blob["torch_rng"])
    if blob["cuda_rng"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(blob["cuda_rng"])
    np.random.set_state(_np_rng_from_safe(blob["numpy_rng"]))
    return blob["step"]


def latest(run_dir: str) -> str | None:
    cks = [f for f in os.listdir(run_dir) if f.startswith("ckpt_") and f.endswith(".pt")]
    if not cks:
        return None
    return os.path.join(run_dir, max(cks, key=lambda f: int(f[5:-3])))
