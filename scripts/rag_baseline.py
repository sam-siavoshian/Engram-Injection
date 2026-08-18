"""RAG baseline (P1) vs EI, head-to-head on the same facts.

The honest comparison a reviewer will demand: does weight memory beat retrieval?
RAG embeds each fact, retrieves top-k for a query, puts the dated chunks in the
prompt, and the frozen base answers. We measure recall, temporal disambiguation of
updated facts (can in-context dated chunks pick the current value?), and prompt-token
cost, then contrast with the EI numbers.

Embeddings use the base model's own mean last-hidden-state (no extra model/download).

    python scripts/rag_baseline.py --seed 0 --topk 4
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from engram.config import EngramConfig
from engram.data.facts import build_persona_facts, current_value, DAY
from engram.eval.scorers import match


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--topk", type=int, default=4)
    a = ap.parse_args()

    name = "Qwen/Qwen2.5-3B-Instruct"
    tok = AutoTokenizer.from_pretrained(name)
    base = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda")
    base.eval()
    facts = build_persona_facts(a.seed, 180, 25, 20)

    # Proper RAG retriever: all-MiniLM-L6-v2 (standard sentence embedder, cached).
    from transformers import AutoModel
    emb_name = "sentence-transformers/all-MiniLM-L6-v2"
    etok = AutoTokenizer.from_pretrained(emb_name)
    emodel = AutoModel.from_pretrained(emb_name).to("cuda").eval()

    @torch.no_grad()
    def embed(text):
        enc = etok(text, return_tensors="pt", truncation=True, max_length=128).to("cuda")
        out = emodel(**enc).last_hidden_state[0]           # (T, d)
        mask = enc["attention_mask"][0].unsqueeze(-1).float()
        v = (out * mask).sum(0) / mask.sum().clamp(min=1)  # mean pooling (MiniLM standard)
        return (v / (v.norm() + 1e-6)).float()

    fact_emb = torch.stack([embed(f.text) for f in facts])       # (N, d)

    @torch.no_grad()
    def answer(user_content, max_new=16):
        # chat-formatted + concise instruction, so retrieval (0.96 @top4) is not lost
        # in verbose generation. Prompt tokens counted on the full templated input.
        text = tok.apply_chat_template(
            [{"role": "system", "content": "Answer with just the value, as few words as possible."},
             {"role": "user", "content": user_content}],
            tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").input_ids.to("cuda")
        out = base.generate(ids, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip(), ids.shape[1]

    def retrieve(q):
        qv = embed(q)
        sims = (fact_emb @ qv)
        idx = torch.topk(sims, a.topk).indices.tolist()
        return [facts[i] for i in idx]

    def context(chunks):
        return "\n".join(f"- (day {int(c.t_i//DAY)}) {c.text}" for c in chunks)

    # recall on non-conflicting facts
    plain = [f for f in facts if f.attribute not in
             {x.attribute for x in facts if x.conflicts_with is not None}]
    hits, ptoks = 0, []
    for f in plain:
        ch = retrieve(f.question)
        p = f"Known facts about the user:\n{context(ch)}\n\nQuestion: {f.question}\nAnswer:"
        r, nt = answer(p); ptoks.append(nt)
        hits += match(r, f.answer)
    recall = hits / len(plain)

    # temporal: current value of updated attributes, dated chunks in context
    pairs = [(facts[f.conflicts_with], f) for f in facts if f.conflicts_with is not None]
    cur_hits = 0
    for old, new in pairs:
        now_day = int(min(180 * DAY, new.t_i + 3 * DAY) // DAY)
        ch = retrieve(new.question)
        p = (f"Today is day {now_day}. Known facts about the user (with the day they were stated):\n"
             f"{context(ch)}\n\nAs of today, {new.question}\nAnswer:")
        r, _ = answer(p)
        cur_hits += match(r, new.answer)
    cur_acc = cur_hits / len(pairs)

    report = {"seed": a.seed, "topk": a.topk,
              "rag_recall_nonconflict": round(recall, 3),
              "rag_current_value_acc": round(cur_acc, 3),
              "rag_avg_prompt_tokens": round(float(np.mean(ptoks)), 1),
              "ei_reference": {"recall": 0.96, "current_value_note": "clock delta +0.092 (3 seeds)",
                               "prompt_tokens": 6, "adapter_mb": 36.5}}
    print("=== RAG vs EI ===")
    print(json.dumps(report, indent=2))
    print(f"RAG: recall {recall:.2f}, current-value {cur_acc:.2f}, ~{report['rag_avg_prompt_tokens']:.0f} "
          f"prompt tokens/query  |  EI: recall 0.96, 6 prompt tokens, facts in 36.5 MB adapter")
    Path("reports").mkdir(exist_ok=True)
    json.dump(report, open(f"reports/rag_vs_ei_seed{a.seed}.json", "w"), indent=2)
    print(f"peak mem: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")


if __name__ == "__main__":
    main()
