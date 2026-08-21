"""LongMemEval (Wu et al., ICLR 2025) assistant-memory benchmark, weight-injection adaptation.

LongMemEval gives each user a long chat history (many dated sessions) and questions whose
answers live somewhere in it. The standard setup puts the history in-context; we instead
INJECT each user's sessions into the adapter weights, keyed by session_date (chi), then answer
the user's questions with the clock set to question_date. This is a fair adaptation (document
it): the haystack becomes parametric memory. Answers are short spans, so we score by normalized
substring match, no LLM judge needed for the closed-answer subset.

    python scripts/longmemeval_run.py --tenants 15 --max-sessions 8 --steps 500 --seed 0
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from huggingface_hub import hf_hub_download

from engram.config import EngramConfig, ARMS_BY_ID
from engram.model_e1 import EngramE1

DAY = 86400.0
REPO = "weaviate/longmemeval-s-cleaned"


def _tau(date_str):
    """'2023/05/20 (Sat) 02:21' -> seconds from 2023-01-01."""
    m = re.match(r"(\d{4})/(\d{2})/(\d{2})", date_str or "")
    if not m:
        return 0.0
    y, mo, d = (int(x) for x in m.groups())
    return ((y - 2023) * 365 + (mo - 1) * 30 + (d - 1)) * DAY


def _norm(s):
    return re.sub(r"[^a-z0-9 ]", " ", s.lower())


def load_longmemeval(n_tenants, max_sessions, seed):
    docs = json.load(open(hf_hub_download(REPO, "longmemeval-s-docs.json", repo_type="dataset")))
    qs = json.load(open(hf_hub_download(REPO, "longmemeval-s-queries.json", repo_type="dataset")))
    by_tenant_sess = defaultdict(list)
    for s in docs:
        by_tenant_sess[s["tenant_id"]].append((_tau(s["session_date"]), s["session_text"]))
    by_tenant_q = defaultdict(list)
    for q in qs:
        by_tenant_q[q["tenant_id"]].append(q)
    tenants = [t for t in by_tenant_q if by_tenant_sess.get(t)]
    rng = np.random.default_rng(seed)
    rng.shuffle(tenants)
    out = []
    for t in tenants[:n_tenants]:
        sess = sorted(by_tenant_sess[t])[:max_sessions]         # earliest sessions (cap for tractability)
        out.append({"tenant": t, "sessions": sess, "questions": by_tenant_q[t]})
    return out


def inject_and_eval(cfg, tenant, steps, device, max_tok):
    """Fresh adapter per tenant: memorize the sessions, then answer the questions."""
    model = EngramE1(cfg, device)
    tok = model.tok
    # pre-tokenize + truncate each session for a bounded LM loss
    sessions = [(tau, tok.decode(tok(txt).input_ids[:max_tok], skip_special_tokens=True))
                for tau, txt in tenant["sessions"]]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)
    rng = np.random.default_rng(0)
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        for _ in range(cfg.batch_size):
            tau, txt = sessions[rng.integers(len(sessions))]
            (model.loss("", txt, tau, 1) / cfg.batch_size).backward()   # raw-LM inject (empty prompt)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
    hits = 0
    for q in tenant["questions"]:
        out = model.generate(q["question"], _tau(q.get("question_date")), max_new=24, version=1)
        gold = _norm(str(q["answer"]))
        if gold and gold in _norm(out):
            hits += 1
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return hits, len(tenant["questions"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="E1-ord-margin")
    ap.add_argument("--tenants", type=int, default=15)
    ap.add_argument("--max-sessions", type=int, default=8)
    ap.add_argument("--max-tok", type=int, default=384)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=8)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    data = load_longmemeval(a.tenants, a.max_sessions, a.seed)
    nq = sum(len(t["questions"]) for t in data)
    print(f"LongMemEval: {len(data)} tenants, {nq} questions, <= {a.max_sessions} sessions each", flush=True)

    cfg = ARMS_BY_ID[a.arm].build(EngramConfig(seed=a.seed, batch_size=a.batch_size, lr=3e-4))
    hits = tot = 0
    for i, tenant in enumerate(data):
        h, n = inject_and_eval(cfg, tenant, a.steps, a.device, a.max_tok)
        hits += h
        tot += n
        print(f"  [{i+1}/{len(data)}] tenant {tenant['tenant'][:8]}: {h}/{n}  (running {hits}/{tot})", flush=True)

    out = {"arm": a.arm, "tenants": len(data), "questions": tot, "max_sessions": a.max_sessions,
           "steps": a.steps, "accuracy": round(hits / max(1, tot), 4)}
    Path("reports").mkdir(exist_ok=True)
    Path(f"reports/longmemeval_s{a.seed}.json").write_text(json.dumps(out, indent=2))
    print("LONGMEMEVAL RESULT:", json.dumps(out), flush=True)
