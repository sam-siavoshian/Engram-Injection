"""Speed + footprint: prompt memory (P0) vs weight memory (EI).

P0 re-reads all facts as a JSON prompt every turn; EI carries them in the adapter
with a zero-fact prompt. We measure prompt length, time-to-first-token, and decode
throughput for a fixed question, plus the adapter footprint. The point: prompt cost
grows with fact count and is paid every turn; adapter cost is paid once.

    python scripts/speed_test.py --run runs_abstain/seed_E1/0 --seed 0
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from engram.config import EngramConfig, ARMS_BY_ID
from engram.data.facts import build_persona_facts, DAY
from engram.model_e1 import EngramE1
from engram.train import checkpoint


def facts_json(facts):
    return json.dumps([{"q": f.question, "a": f.answer} for f in facts])


@torch.no_grad()
def timed_generate(m, prompt, tau, max_new=24):
    ids = m.tok(prompt, return_tensors="pt").input_ids.to(m.device)
    torch.cuda.synchronize(); t0 = time.time()
    logits = m._logits(ids, tau, m.cfg.chi_channel)     # prefill -> first-token logits
    _ = logits[0, -1].argmax()
    torch.cuda.synchronize(); ttft = time.time() - t0
    t1 = time.time(); out = m.generate(prompt, tau, max_new=max_new)
    torch.cuda.synchronize(); dt = time.time() - t1
    ntok = max(1, len(m.tok(out).input_ids))
    return {"prompt_tokens": ids.shape[1], "ttft_s": round(ttft, 3),
            "tok_per_s": round(ntok / dt, 1)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs_abstain/seed_E1/0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1000)
    a = ap.parse_args()

    cfg = ARMS_BY_ID["E1"].build(EngramConfig(seed=a.seed, max_steps=a.steps,
                                              n_update_pairs=25, n_stable_pref=20))
    facts = build_persona_facts(a.seed, cfg.window_days, 25, 20)
    m = EngramE1(cfg, "cuda")
    ck = checkpoint.latest(a.run)
    checkpoint.load(ck, m, torch.optim.AdamW([p for p in m.parameters() if p.requires_grad]), "cuda")

    q = facts[0].question
    p0_prompt = f"Facts about the user: {facts_json(facts)}\n\nQuestion: {q}\nAnswer:"
    ei_prompt = q

    # warmup
    for _ in range(2):
        m.generate(ei_prompt, 30 * DAY, max_new=4)

    p0 = timed_generate(m, p0_prompt, 30 * DAY)          # facts in prompt
    ei = timed_generate(m, ei_prompt, 30 * DAY)          # facts in adapter
    adapter_bytes = sum(p.numel() * p.element_size() for p in m.parameters() if p.requires_grad)

    report = {"n_facts": len(facts),
              "P0_prompt_memory": p0, "EI_weight_memory": ei,
              "adapter_mb": round(adapter_bytes / 2**20, 1),
              "prompt_token_ratio": round(p0["prompt_tokens"] / max(1, ei["prompt_tokens"]), 1)}
    print("=== SPEED / FOOTPRINT ===")
    print(json.dumps(report, indent=2))
    print(f"P0 re-reads {p0['prompt_tokens']} tokens every turn; EI prompt is "
          f"{ei['prompt_tokens']} tokens (facts in a {report['adapter_mb']} MB adapter, written once).")
    Path("reports").mkdir(exist_ok=True)
    json.dump(report, open("reports/speed_test.json", "w"), indent=2)
    print(f"peak mem: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
