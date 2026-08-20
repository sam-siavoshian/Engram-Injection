"""MPS feasibility smoke: load the 3B on the given device, time 1 backward + 1 generate.
Tells us whether the Mac mini can carry a real benchmark in parallel with Spark.

    uv run --project ~/Desktop/nanogld python scripts/smoke_mps.py mps
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from engram.config import EngramConfig, ARMS_BY_ID
from engram.model_e1 import EngramE1

dev = sys.argv[1] if len(sys.argv) > 1 else "mps"
cfg = ARMS_BY_ID["E1-ord-margin"].build(EngramConfig(seed=1, batch_size=2, lr=3e-4))

t = time.time()
m = EngramE1(cfg, dev)
print(f"[{dev}] model load: {time.time()-t:.1f}s", flush=True)

t = time.time()
loss = m.loss("What is the capital?", " Paris", 0.0, 1)
loss.backward()
print(f"[{dev}] 1 train step (bwd): {time.time()-t:.2f}s  loss={float(loss):.3f}", flush=True)

t = time.time()
out = m.generate("What is the capital?", 0.0, max_new=8, version=1)
print(f"[{dev}] 1 generate(8 tok): {time.time()-t:.2f}s  out={out!r}", flush=True)
print("SMOKE OK", flush=True)
