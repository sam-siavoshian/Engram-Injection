"""E1 trainer: arm-aware, resumable, observable (ENGINEERING 3, 5, 6)."""
from __future__ import annotations

import json
import math
import os
import signal
import time

import numpy as np
import torch

from ..config import EngramConfig
from ..data.facts import build_persona_facts, DAY
from ..data.episodes import sample_episode, current_value_episode, abstention_episode
from ..model_e1 import EngramE1
from . import checkpoint
from .metrics import MetricLog, alpha_norms


_PREEMPT = {"stop": False}


def _install_preempt_handler():
    """SIGTERM/SIGINT -> checkpoint at the next step boundary and exit clean.
    Lets Omar preempt the shared GPU without corrupting a run (ENGINEERING 5.2)."""
    def handler(signum, frame):
        _PREEMPT["stop"] = True
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, handler)
        except (ValueError, OSError):
            pass  # not in main thread (e.g. under a test runner); skip


def _lr_at(step: int, cfg: EngramConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    p = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def _tau_for_arm(tau_q: float, fact_t: float, cfg: EngramConfig, rng: np.random.Generator) -> float:
    if cfg.shuffle_time:      # C2: random clock, decoupled from the fact
        return float(rng.uniform(0, cfg.window_days * DAY))
    if cfg.constant_time:     # C3: one fixed clock for everything
        return 30 * DAY
    return tau_q


def _maybe_time_text(prompt: str, fact_t: float, cfg: EngramConfig) -> str:
    if cfg.time_as_text:      # A2: timestamp in the tokens instead of the channel
        return f"(recorded on day {int(fact_t // DAY)}) {prompt}"
    return prompt


def train(cfg: EngramConfig, run_dir: str, device: str = "cuda") -> dict:
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({**cfg.__dict__, "hash": cfg.hash()}, f, indent=2, default=list)
    metrics = MetricLog(os.path.join(run_dir, "metrics.jsonl"))
    hb = os.path.join(run_dir, "heartbeat")

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    facts = build_persona_facts(cfg.seed, cfg.window_days, cfg.n_update_pairs, cfg.n_stable_pref)
    if cfg.scramble_facts:    # C4: permute answers so text no longer maps to facts
        ans = [f.answer for f in facts]
        perm = np.random.default_rng(cfg.seed).permutation(len(ans))
        facts = [f.__class__(**{**f.__dict__, "answer": ans[perm[i]]}) for i, f in enumerate(facts)]
    updated_attrs = sorted({f.attribute for f in facts if f.conflicts_with is not None})
    updated_set = set(updated_attrs)
    # plain recall/temporal episodes NEVER touch update-pair facts, so no stale
    # value is ever trained as a target at a post-update time (W2 contradiction fix).
    # Update attributes are taught only through balanced current-value episodes.
    plain_pool = [f for f in facts if f.attribute not in updated_set] or facts

    model = EngramE1(cfg, device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=cfg.lr, weight_decay=cfg.weight_decay)
    rng = np.random.default_rng(cfg.seed)

    start = 0
    ck = checkpoint.latest(run_dir)
    if ck:
        start = checkpoint.load(ck, model, opt, device) + 1
        metrics.write(event="resume", step=start, ckpt=os.path.basename(ck))

    _PREEMPT["stop"] = False
    _install_preempt_handler()

    try:
        for step in range(start, cfg.max_steps):
            if _PREEMPT["stop"]:
                _save_rotate(run_dir, model, opt, step, cfg.keep_last)
                metrics.write(event="preempted", step=step)
                _sentinel(run_dir, ".preempted", {"step": step, "resumable": True})
                return {"status": "preempted", "step": step}
            lr = _lr_at(step, cfg)
            for g in opt.param_groups:
                g["lr"] = lr

            # Accumulate a batch of episodes so each update fits many facts jointly
            # instead of chasing one (fixes catastrophic interference at N=100).
            opt.zero_grad(set_to_none=True)
            batch_loss = 0.0
            last_kind = "recall"
            for _ in range(cfg.batch_size):
                r = rng.random()
                # abstention episodes teach "I don't know" on out-of-scope questions
                # (fixes confabulation); current-value episodes teach the clock; rest
                # are recall/temporal.
                if r < cfg.abstain_episode_p:
                    prompt, answer, tau_q, last_kind, version = abstention_episode(rng, cfg.window_days)
                    fact_t = tau_q
                elif updated_attrs and r < cfg.abstain_episode_p + cfg.conf_episode_p:
                    prompt, answer, tau_q, last_kind, version = current_value_episode(
                        facts, updated_attrs, rng, cfg.window_days, cfg.offset_holdout)
                    fact_t = tau_q  # tau_q already the query time for these
                else:
                    fact = plain_pool[rng.integers(len(plain_pool))]
                    prompt, answer, tau_q, last_kind, version = sample_episode(
                        fact, rng, cfg.window_days, cfg.offset_holdout)
                    fact_t = fact.t_i
                prompt = _maybe_time_text(prompt, fact_t, cfg)
                tau = _tau_for_arm(tau_q, fact_t, cfg, rng)
                loss = model.loss(prompt, answer, tau, version) / cfg.batch_size
                loss.backward()
                batch_loss += loss.item() * cfg.batch_size
            batch_loss /= cfg.batch_size

            # Phase 5: temporal-margin hinge. Push logP(new)-logP(old) below -mu
            # before the update and above +mu after, so the swing actually crosses
            # zero (drives the answer flip, not just a bigger margin).
            if cfg.temporal_margin_lambda > 0 and updated_attrs and rng.random() < cfg.temporal_margin_p:
                attr = updated_attrs[rng.integers(len(updated_attrs))]
                pair = [f for f in facts if f.attribute == attr]
                old_f = min(pair, key=lambda f: f.t_i)
                new_f = max(pair, key=lambda f: f.t_i)
                q = new_f.question
                t_before = (old_f.t_i + new_f.t_i) / 2.0
                t_after = min(cfg.window_days * 86400.0, new_f.t_i + 3 * 86400.0)
                m_before = model.margin(q, new_f.answer, old_f.answer, t_before, version=1)
                m_after = model.margin(q, new_f.answer, old_f.answer, t_after, version=2)
                mu = cfg.temporal_margin_mu
                Lt = torch.clamp(mu + m_before, min=0.0) + torch.clamp(mu - m_after, min=0.0)
                (cfg.temporal_margin_lambda * Lt).backward()

            gnorm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], cfg.grad_clip)
            opt.step()

            if step % 20 == 0:
                rec = {"step": step, "loss": round(batch_loss, 4), "lr": round(lr, 6),
                       "grad_norm": round(float(gnorm), 4), "kind": last_kind}
                rec.update({k: round(v, 5) for k, v in alpha_norms(model).items()
                            if k == "alpha_mean"})
                metrics.write(**rec)
            if step % 60 == 0:
                with open(hb, "w") as f:
                    f.write(str(time.time()))

            if step > 0 and step % cfg.ckpt_every == 0:
                _save_rotate(run_dir, model, opt, step, cfg.keep_last)

        _save_rotate(run_dir, model, opt, cfg.max_steps, cfg.keep_last)
        result = {"status": "done", "final_loss": round(batch_loss, 4),
                  "trainable": model.trainable_count(), "steps": cfg.max_steps}
        _sentinel(run_dir, ".done", result)
        return result
    except Exception as e:  # noqa: BLE001
        import traceback
        _sentinel(run_dir, ".failed", {"error": str(e), "tb": traceback.format_exc()[-2000:]})
        raise


def _save_rotate(run_dir, model, opt, step, keep_last):
    path = os.path.join(run_dir, f"ckpt_{step}.pt")
    checkpoint.save(path, model, opt, step)
    cks = sorted((f for f in os.listdir(run_dir) if f.startswith("ckpt_") and f.endswith(".pt")),
                 key=lambda f: int(f[5:-3]))
    for old in cks[:-keep_last]:
        os.remove(os.path.join(run_dir, old))


def _sentinel(run_dir, name, payload):
    with open(os.path.join(run_dir, name), "w") as f:
        json.dump(payload, f, indent=2)
