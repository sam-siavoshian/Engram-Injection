"""Reliability grounding for ENGINEERING.md: checkpoint round-trip + resume determinism.

Proves the two claims Sam's prod bar cares about most:
  R1  checkpoint round-trip is BITWISE exact (save -> destroy -> load -> identical weights)
  R2  a run that CRASHES and RESUMES from a checkpoint reproduces the
      uninterrupted run (per-step loss + final weights within GPU tolerance)

Doubles as the reference implementation of the atomic-checkpoint helper the
real trainer will use. E1 (monolithic LoRA) stack, 4-fact fixture.
"""
import os
import sys
import hashlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn.functional as F
from model.qwen_time import QwenTimeConfig, build_qwen_time

DEV = "cuda"
CKPT = "/tmp/saam_resume_ckpt.pt"
FACTS = [
    ("Saam's favorite color is", " blue", 259200.0),
    ("Saam's brother is named", " John", 86400.0),
    ("Saam moved to the city of", " Denver", 604800.0),
    ("Saam's job title is", " engineer", 3600.0),
]


def seed_all(s=0):
    os.environ["PYTHONHASHSEED"] = str(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def trainable_vec(model):
    parts = [p.detach().float().flatten().cpu() for _, p in sorted(model.named_parameters()) if p.requires_grad]
    return torch.cat(parts)


def vec_sig(v):
    h = hashlib.sha256(v.numpy().tobytes()).hexdigest()[:16]
    return h, float(v.norm())


def save_ckpt(path, model, opt, step):
    """Atomic: write temp then os.replace. Only trainable params + opt + step + rng."""
    trainable = {k: v for k, v in model.state_dict().items()
                 if dict(model.named_parameters()).get(k) is not None
                 and dict(model.named_parameters())[k].requires_grad}
    blob = {
        "step": step,
        "trainable": trainable,
        "opt": opt.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
        "numpy_rng": np.random.get_state(),
    }
    tmp = path + ".tmp"
    torch.save(blob, tmp)
    os.replace(tmp, path)          # POSIX-atomic rename; no partial ckpt ever visible
    return set(trainable.keys())


def load_ckpt(path, model, opt):
    # Load to CPU so RNG ByteTensors stay CPU (set_rng_state requires that).
    blob = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(blob["trainable"], strict=False)   # copies into on-device params
    opt.load_state_dict(blob["opt"])
    for st in opt.state.values():                            # move optimizer moments to device
        for k, v in st.items():
            if torch.is_tensor(v):
                st[k] = v.to(DEV)
    torch.set_rng_state(blob["torch_rng"])
    torch.cuda.set_rng_state_all(blob["cuda_rng"])
    np.random.set_state(blob["numpy_rng"])
    return blob["step"]


def make_model():
    m = build_qwen_time(QwenTimeConfig())
    m.to(DEV)
    return m


def batch(model, i):
    prompt, ans, tau = FACTS[i % len(FACTS)]
    ids = model.tokenizer(prompt + ans, return_tensors="pt").input_ids.to(DEV)
    plen = model.tokenizer(prompt, return_tensors="pt").input_ids.shape[1]
    return ids, plen, tau


def step(model, opt, i):
    ids, plen, tau = batch(model, i)
    out = model(ids, tau_t=tau)
    logits = out["logits"]
    logits = logits.unsqueeze(0) if logits.dim() == 2 else logits
    lbl = ids[:, 1:].clone()
    lbl[:, : plen - 1] = -100
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)).float(),
                           lbl.reshape(-1), ignore_index=-100)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    opt.step()
    return loss.item()


TOTAL, CRASH_AT = 12, 6

print("=" * 66)
print("Continuous run (baseline): 12 steps, no interruption")
seed_all(0)
m = make_model()
opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
cont_losses = [step(m, opt, i) for i in range(TOTAL)]
cont_sig = vec_sig(trainable_vec(m))
print(f"  losses: {[round(x,4) for x in cont_losses]}")
print(f"  final weights: sha={cont_sig[0]} norm={cont_sig[1]:.6f}")
del m, opt
torch.cuda.empty_cache()

print("=" * 66)
print(f"Interrupted run: {CRASH_AT} steps -> checkpoint -> DESTROY -> load -> {TOTAL-CRASH_AT} steps")
seed_all(0)
m = make_model()
opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
res_losses = [step(m, opt, i) for i in range(CRASH_AT)]
saved_keys = save_ckpt(CKPT, m, opt, CRASH_AT)
pre_crash_sig = vec_sig(trainable_vec(m))
assert not os.path.exists(CKPT + ".tmp"), "temp ckpt left behind (non-atomic)"
print(f"  checkpointed {len(saved_keys)} trainable tensors at step {CRASH_AT}, size {os.path.getsize(CKPT)/2**20:.1f} MiB")

# ---- simulate crash: obliterate model + optimizer + caches ----
del m, opt
torch.cuda.empty_cache()

# ---- R1: round-trip exactness on a fresh model ----
m = make_model()
opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
resumed_step = load_ckpt(CKPT, m, opt)
post_load_sig = vec_sig(trainable_vec(m))
r1 = (post_load_sig[0] == pre_crash_sig[0])
print(f"  R1 round-trip: pre={pre_crash_sig[0]}  post={post_load_sig[0]}  ->  {'EXACT' if r1 else 'MISMATCH'}")

# ---- R2: resume and finish ----
res_losses += [step(m, opt, i) for i in range(resumed_step, TOTAL)]
res_sig = vec_sig(trainable_vec(m))
print(f"  losses: {[round(x,4) for x in res_losses]}")
print(f"  final weights: sha={res_sig[0]} norm={res_sig[1]:.6f}")

print("=" * 66)
loss_gap = max(abs(a - b) for a, b in zip(cont_losses, res_losses))
weight_gap = abs(cont_sig[1] - res_sig[1])
print(f"R1 checkpoint round-trip exact : {r1}")
print(f"R2 max per-step loss gap       : {loss_gap:.2e}")
print(f"R2 final-weight norm gap       : {weight_gap:.2e}")
print(f"R2 final-weight sha match      : {cont_sig[0] == res_sig[0]}")
ok = r1 and loss_gap < 1e-3 and weight_gap < 1e-3
print("RESUME TEST:", "PASS" if ok else "FAIL")
print(f"peak mem: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
os.remove(CKPT)
