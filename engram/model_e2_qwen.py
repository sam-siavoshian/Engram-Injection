"""E2 wired into a frozen Qwen (PROPOSAL 4.2, route 3 for the temporal claim).

Frozen Qwen + an EngramBank whose contribution is injected at mid-band layers via
forward hooks. Unlike E1, E2 does not use FiLM: the clock enters ONLY through the
gate, which compares chi(tau_now) to each unit's frozen key chi(t_i). Because the
timestamp is an explicit stored key rather than a signal the model must learn to
exploit, E2 structurally sidesteps the primacy bias that made E1's channel sit
unused (W2 diagnosis).

The bank's value pairs, gate, and metric are the only trainables; the base is
frozen and never in the optimizer. Keys are set at write time and frozen.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .chrono import TIMESCALES, encode
from .config import EngramConfig
from .model_e2 import EngramBank


class EngramE2:
    def __init__(self, cfg: EngramConfig, facts, device: str = "cuda", content_mode: bool = False):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.cfg = cfg
        self.device = device
        self.content_mode = content_mode
        self.tok = AutoTokenizer.from_pretrained(cfg.base_model, trust_remote_code=True)
        self.base = AutoModelForCausalLM.from_pretrained(
            cfg.base_model, dtype=torch.bfloat16, trust_remote_code=True)
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.base.to(device)
        d = self.base.config.hidden_size

        self._layers = self.base.model.layers
        self.e2_layers = list(cfg.e2_layers)
        self.layer_pos = {gl: i for i, gl in enumerate(self.e2_layers)}   # global -> bank index
        self.bank = EngramBank(d, len(self.e2_layers), d_chi=len(TIMESCALES) * 2 + 1,
                               capacity=max(64, len(facts) + 8),
                               decay_lambda=cfg.e2_decay_lambda).to(device)

        # install one memory unit per fact: frozen key chi(t_i), zero-init values
        for i, f in enumerate(facts):
            key = torch.tensor(encode(f.t_i), dtype=torch.float32, device=device)
            self.bank.write_key(i, key, t_write=f.t_i)
        self._fact_key = {f.id: i for i, f in enumerate(facts)}

        # content routing (for recall/forgetting): key each unit by the mean input
        # embedding of its question, and route each query to the nearest key. Gives
        # clean per-fact addressing so deletion is local.
        if content_mode:
            self.bank.content_route = True
            emb = self.base.get_input_embeddings()
            with torch.no_grad():
                for i, f in enumerate(facts):
                    qids = self.tok(f.question, return_tensors="pt").input_ids.to(device)
                    self.bank.content_keys[i] = emb(qids)[0].mean(0).float()

        self._chi_now = None
        self._tau_now = 0.0
        self._hooks = []
        self._install()

    def _install(self):
        for gl in self.e2_layers:
            pos = self.layer_pos[gl]

            def mk(pos):
                def hook(module, args, output):
                    if self._chi_now is None:
                        return output
                    h = output[0] if isinstance(output, tuple) else output
                    h2 = self.bank(h.float(), pos, self._chi_now, tau_now=self._tau_now,
                                   top_k=self.cfg.e2_topk).to(h.dtype)
                    return (h2,) + output[1:] if isinstance(output, tuple) else h2
                return hook
            self._hooks.append(self._layers[gl].register_forward_hook(mk(pos)))

    def parameters(self):
        return self.bank.parameters()

    def named_parameters(self):
        return self.bank.named_parameters()

    def state_dict(self):
        return self.bank.state_dict()

    def load_state_dict(self, sd, strict=False):
        return self.bank.load_state_dict(sd, strict=strict)

    def trainable_count(self) -> int:
        return sum(p.numel() for p in self.bank.parameters() if p.requires_grad)

    @torch.no_grad()
    def set_route(self, question: str):
        """Content routing: pick the unit whose key best matches this question.
        Called with the QUESTION (not question+answer) so training and recall route
        the same unit."""
        if not self.bank.content_route:
            return
        emb = self.base.get_input_embeddings()
        qids = self.tok(question, return_tensors="pt").input_ids.to(self.device)
        qref = emb(qids)[0].mean(0).float()
        sim = torch.nn.functional.cosine_similarity(self.bank.content_keys, qref[None, :], dim=1)
        sim = sim.masked_fill(~self.bank.alive, -1e9)
        self.bank._forced_unit = int(sim.argmax())

    def _run(self, ids, tau):
        self._chi_now = torch.tensor(encode(tau), dtype=torch.float32, device=self.device)
        self._tau_now = float(tau)
        try:
            out = self.base(input_ids=ids, return_dict=True)
        finally:
            self._chi_now = None
        return out.logits

    def loss(self, prompt: str, answer: str, tau: float) -> torch.Tensor:
        self.set_route(prompt)
        ids = self.tok(prompt + answer, return_tensors="pt").input_ids.to(self.device)
        plen = self.tok(prompt, return_tensors="pt").input_ids.shape[1]
        logits = self._run(ids, tau)
        lbl = ids[:, 1:].clone()
        lbl[:, : plen - 1] = -100
        return F.cross_entropy(logits[0, :-1].float(), lbl[0], ignore_index=-100)

    @torch.no_grad()
    def generate(self, prompt: str, tau: float, max_new: int = 24) -> str:
        self.set_route(prompt)                    # route once by the question, fixed during decode
        ids = self.tok(prompt, return_tensors="pt").input_ids.to(self.device)
        newline = self.tok("\n", add_special_tokens=False).input_ids
        cur = ids
        for _ in range(max_new):
            logits = self._run(cur, tau)
            tid = logits[0, -1].argmax().item()
            if tid == self.tok.eos_token_id or (newline and tid in newline):
                break
            cur = torch.cat([cur, torch.tensor([[tid]], device=self.device)], dim=1)
        return self.tok.decode(cur[0, ids.shape[1]:], skip_special_tokens=True).strip()

    def delete_fact(self, fact_id: int):
        """Exact unlearning: drop the unit for this fact (MATH Prop 4)."""
        self.bank.delete(self._fact_key[fact_id])
