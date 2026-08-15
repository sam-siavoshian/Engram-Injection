"""E1 vs A1 on the probe that actually isolates the clock (BENCHMARKS mech 2).

The discriminating test: query an updated fact at a time BEFORE the update.
Gold = OLD value. A clock-reader returns old; a text-guesser that learned
"emit the newest value" returns new and fails. Also a clock-shift test: does
the same question flip old->new as tau crosses the update time.

Evals saved checkpoints only, no retraining.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path("~/Desktop/saam-engram").expanduser()))

import torch
from engram.config import EngramConfig, ARMS_BY_ID
from engram.data.facts import build_persona_facts, DAY
from engram.model_e1 import EngramE1
from engram.train import checkpoint
from engram.eval.scorers import match


def load(arm):
    cfg = ARMS_BY_ID[arm].build(EngramConfig(seed=0, max_steps=400))
    m = EngramE1(cfg, "cuda")
    ck = checkpoint.latest(f"runs/{arm}/0")
    checkpoint.load(ck, m, torch.optim.AdamW([p for p in m.parameters() if p.requires_grad]), "cuda")
    return m, cfg


facts = build_persona_facts(0)
pairs = [(facts[f.conflicts_with], f) for f in facts if f.conflicts_with is not None]
print(f"{len(pairs)} update pairs\n")

for arm in ("E1", "A1"):
    m, cfg = load(arm)
    cur_hits = prior_hits = flips = 0
    for old, new in pairs:
        t_after = min(180 * DAY, new.t_i + 3 * DAY)
        t_before = (old.t_i + new.t_i) / 2         # strictly between the two writes
        ans_after = m.generate(new.question, t_after)
        ans_before = m.generate(new.question, t_before)
        cur_hits += match(ans_after, new.answer)          # after update -> new
        prior_hits += match(ans_before, old.answer)       # before update -> OLD (the clock test)
        # clock-shift: answer should differ between before/after, moving toward new later
        flips += (not match(ans_before, ans_after)) and match(ans_after, new.answer)
        if arm == "E1":
            print(f"  {new.attribute:16} old={old.answer:14} new={new.answer:14} "
                  f"before->{ans_before[:14]:14} after->{ans_after[:14]:14}")
    n = len(pairs)
    print(f"[{arm}]  current(after)={cur_hits}/{n}  PRIOR(before)={prior_hits}/{n}  "
          f"clock-shift flips={flips}/{n}\n")
