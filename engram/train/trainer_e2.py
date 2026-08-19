"""E2 trainer: joint training of engram-bank units via the contrastive curriculum.

Same episode machinery and reliability as E1 (batched, resumable, observable), but
optimizes the bank (values + gate + metric) on a frozen Qwen. Keys are frozen
chi(t_i). The clock enters only through the gate, so E2 is route 3 for the
temporal claim.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch

from ..config import EngramConfig
from ..data.facts import build_persona_facts
from ..data.episodes import sample_episode, current_value_episode
from ..model_e2_qwen import EngramE2
from . import checkpoint
from .metrics import MetricLog
from .trainer_e1 import _lr_at, _sentinel, _save_rotate, _install_preempt_handler, _PREEMPT


def train(cfg: EngramConfig, run_dir: str, device: str = "cuda") -> dict:
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({**cfg.__dict__, "hash": cfg.hash(), "arch": "E2"}, f, indent=2, default=list)
    metrics = MetricLog(os.path.join(run_dir, "metrics.jsonl"))

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    facts = build_persona_facts(cfg.seed, cfg.window_days, cfg.n_update_pairs, cfg.n_stable_pref)
    updated_attrs = sorted({f.attribute for f in facts if f.conflicts_with is not None})
    updated_set = set(updated_attrs)
    plain_pool = [f for f in facts if f.attribute not in updated_set] or facts

    model = EngramE2(cfg, facts, device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=cfg.lr, weight_decay=cfg.weight_decay)
    rng = np.random.default_rng(cfg.seed)

    start = 0
    ck = checkpoint.latest(run_dir)
    if ck:
        start = checkpoint.load(ck, model, opt, device) + 1

    _PREEMPT["stop"] = False
    _install_preempt_handler()
    try:
        for step in range(start, cfg.max_steps):
            if _PREEMPT["stop"]:
                _save_rotate(run_dir, model, opt, step, cfg.keep_last)
                _sentinel(run_dir, ".preempted", {"step": step, "resumable": True})
                return {"status": "preempted", "step": step}
            lr = _lr_at(step, cfg)
            for g in opt.param_groups:
                g["lr"] = lr

            opt.zero_grad(set_to_none=True)
            bl = 0.0
            for _ in range(cfg.batch_size):
                if updated_attrs and rng.random() < cfg.conf_episode_p:
                    p, a, tau, _, _ = current_value_episode(facts, updated_attrs, rng,
                                                            cfg.window_days, cfg.offset_holdout)
                else:
                    f = plain_pool[rng.integers(len(plain_pool))]
                    p, a, tau, _, _ = sample_episode(f, rng, cfg.window_days, cfg.offset_holdout)
                loss = model.loss(p, a, tau) / cfg.batch_size
                loss.backward()
                bl += loss.item() * cfg.batch_size
            gnorm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], cfg.grad_clip)
            opt.step()

            if step % 20 == 0:
                metrics.write(step=step, loss=round(bl / cfg.batch_size, 4), lr=round(lr, 6),
                              grad_norm=round(float(gnorm), 4), n_alive=model.bank.n_alive())
            if step > 0 and step % cfg.ckpt_every == 0:
                _save_rotate(run_dir, model, opt, step, cfg.keep_last)

        _save_rotate(run_dir, model, opt, cfg.max_steps, cfg.keep_last)
        res = {"status": "done", "final_loss": round(bl / cfg.batch_size, 4),
               "trainable": model.trainable_count(), "steps": cfg.max_steps}
        _sentinel(run_dir, ".done", res)
        return res
    except Exception as e:  # noqa: BLE001
        import traceback
        _sentinel(run_dir, ".failed", {"error": str(e), "tb": traceback.format_exc()[-2000:]})
        raise
