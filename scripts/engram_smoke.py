"""Engram Injection - Phase 0 smoke test on Spark (GB10).

End-to-end plumbing check for paper 3: load frozen Qwen2.5-3B-Instruct
with the series' 31-dim chronometric channel + LoRA, take a few
optimizer steps on one timestamped fact, verify the loss moves and the
fact becomes the argmax continuation. No science here, only plumbing.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from model.qwen_time import QwenTimeConfig, build_qwen_time

FACT_PROMPT = "Saam's favorite color is"
FACT_ANSWER = " blue"
TAU_WRITE = 259200.0  # fact written 3 days ago


def main():
    assert torch.cuda.is_available(), "CUDA missing"
    dev = "cuda"
    cfg = QwenTimeConfig()
    print(f"base={cfg.base_model_name} n_timescales={len(cfg.timescales)} "
          f"lora_rank={cfg.lora_rank} injection={cfg.injection_type}")
    t0 = time.time()
    m = build_qwen_time(cfg)
    m.to(dev)
    print(f"load: {time.time()-t0:.1f}s  trainable={m.trainable_parameter_count():,}")

    chi = m.chrono(torch.tensor(TAU_WRITE, device=dev))
    print(f"chi dim={chi.shape[-1]}  head={[round(v, 4) for v in chi.flatten()[:3].tolist()]}  "
          f"log1p={chi.flatten()[-1].item():.3f}")

    tok = m.tokenizer
    ids = tok(FACT_PROMPT + FACT_ANSWER, return_tensors="pt").input_ids.to(dev)
    prompt_len = tok(FACT_PROMPT, return_tensors="pt").input_ids.shape[1]

    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-3)

    def loss_fn():
        out = m(ids, tau_t=TAU_WRITE)
        logits = out["logits"]
        if logits.dim() == 2:
            logits = logits.unsqueeze(0)
        shift_logits = logits[:, :-1]
        shift_labels = ids[:, 1:].clone()
        shift_labels[:, : prompt_len - 1] = -100
        return torch.nn.functional.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)).float(),
            shift_labels.reshape(-1),
            ignore_index=-100,
        )

    losses = []
    for step in range(15):
        t1 = time.time()
        opt.zero_grad(set_to_none=True)
        loss = loss_fn()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        print(f"step {step:02d} loss={loss.item():.4f} ({time.time()-t1:.2f}s)", flush=True)

    with torch.no_grad():
        out = m(tok(FACT_PROMPT, return_tensors="pt").input_ids.to(dev), tau_t=TAU_WRITE)
        logits = out["logits"]
        if logits.dim() == 3:
            logits = logits[0]
        nxt = tok.decode(logits[-1].argmax())
    print(f"argmax continuation of '{FACT_PROMPT}': '{nxt}'")
    print(f"loss first={losses[0]:.3f} last={losses[-1]:.3f}")
    print(f"peak mem: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
    ok = losses[-1] < losses[0] * 0.5
    print("SMOKE:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
