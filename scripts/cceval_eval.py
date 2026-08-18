"""CrossCodeEval fidelity + arm eval for the EI-coding experiment.

Task: given cross-file context + in-file prefix, complete the next line; score
exact-match (EM) and edit-similarity (ES) against groundtruth. Reproduces the
Qwen2.5-Coder harness setup (cross-file context capped 2048 tokens, max seq 8192,
next-line completion). Qwen2.5-Coder-7B base published: EM 49.3 / ES 83.1 (Python
avg is a component). This runs the plain model (no EI) for the fidelity check and
the no-context / full-context arms.

    python scripts/cceval_eval.py --model Qwen/Qwen2.5-Coder-7B-Instruct \
        --data cceval/data/python/line_completion_rg1_bm25.jsonl --arm full --n 300
"""
import argparse
import difflib
import json
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CROSSFILE_CAP = 2048
MAX_SEQ = 8192
MAX_NEW = 50


def edit_sim(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()


def build_prompt(tok, rec, arm):
    # Faithful Qwen2.5-Coder repo-level FIM format: <|repo_name|> + <|file_sep|>
    # separators for cross-file context, then the target file with FIM. arm "none"
    # drops the cross-file block.
    prefix = rec["prompt"]
    suffix = rec.get("right_context", "")[:2000]
    meta = rec.get("metadata", {})
    if isinstance(meta, str):
        try:
            import ast as _ast
            meta = _ast.literal_eval(meta)
        except Exception:
            meta = {}
    repo = meta.get("repository", "repo")
    fpath = meta.get("file", "main.py")
    head = f"<|repo_name|>{repo}"
    if arm != "none":
        xtext = rec["crossfile_context"]
        xtext = xtext["text"] if isinstance(xtext, dict) else xtext
        xids = tok(xtext, add_special_tokens=False).input_ids[:CROSSFILE_CAP]  # 2048 cap (Qwen)
        head += f"<|file_sep|>{tok.decode(xids)}"
    return f"{head}<|file_sep|>{fpath}\n<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--data", default="cceval/data/python/line_completion_rg1_bm25.jsonl")
    ap.add_argument("--arm", choices=["none", "full"], default="full")
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()

    recs = [json.loads(l) for l in open(a.data)][: a.n]
    nl = tok("\n", add_special_tokens=False).input_ids
    em = es = 0
    ptoks = []
    for i, rec in enumerate(recs):
        prompt = build_prompt(tok, rec, a.arm)
        ids = tok(prompt, return_tensors="pt", truncation=True, max_length=MAX_SEQ - MAX_NEW).input_ids.to("cuda")
        ptoks.append(ids.shape[1])
        with torch.no_grad():
            gen = model.generate(ids, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.eos_token_id)
            raw = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
        # CrossCodeEval scores the FIRST predicted line (code newlines merge with
        # indentation into single tokens, so we split on decode, not on token id).
        pred = raw.split("\n")[0].strip()
        gt = rec["groundtruth"].split("\n")[0].strip()
        em += int(pred == gt)
        es += edit_sim(pred, gt)
        if i % 50 == 0:
            print(f"  {i}/{len(recs)} EM={em/(i+1):.3f} ES={es/(i+1):.3f}", flush=True)

    n = len(recs)
    print(f"\n=== CrossCodeEval {a.arm} ({n} ex, {a.data.split('/')[-2]}) ===")
    print(f"EM = {100*em/n:.2f}   ES = {100*es/n:.2f}   avg prompt tokens = {sum(ptoks)/n:.0f}")
    print(f"(Qwen2.5-Coder-7B base published: EM 49.3 / ES 83.1)")
