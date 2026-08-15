"""Diagnose E1 low recall: show gold vs generated, and greedy-vs-teacher signal."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path("~/Desktop/saam-engram").expanduser()))

import torch
from engram.config import EngramConfig, ARMS_BY_ID
from engram.data.facts import build_persona_facts, DAY
from engram.model_e1 import EngramE1
from engram.train import checkpoint

cfg = ARMS_BY_ID["E1"].build(EngramConfig(seed=0, max_steps=800))
facts = build_persona_facts(0)
m = EngramE1(cfg, "cuda")
ck = checkpoint.latest("runs/E1/0")
checkpoint.load(ck, m, torch.optim.AdamW([p for p in m.parameters() if p.requires_grad]), "cuda")
print("loaded", ck)

# teacher-forced argmax on the answer's first token: can the model even place the fact?
def first_tok_ok(f, tau):
    ids = m.tok(f.question + f.answer, return_tensors="pt").input_ids.to("cuda")
    plen = m.tok(f.question, return_tensors="pt").input_ids.shape[1]
    logits = m._logits(ids, tau, cfg.chi_channel)
    pred = logits[0, plen-1].argmax().item()
    gold = ids[0, plen].item()
    return pred == gold

for f in facts[:14]:
    tau = min(180*DAY, f.t_i + 3*DAY)
    gen = m.generate(f.question, tau, max_new=16)
    ft = first_tok_ok(f, tau)
    print(f"[{f.category[:4]}] Q={f.question[:42]:42} gold={f.answer[:18]:18} gen={gen[:26]:26} firsttok={ft}")

# how many of ALL 100 place the correct first answer token (teacher-forced)?
ok = sum(first_tok_ok(f, min(180*DAY, f.t_i+3*DAY)) for f in facts)
print(f"teacher-forced first-token recall: {ok}/100")
