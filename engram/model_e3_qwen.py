"""E3 joint bank wired into a frozen Qwen (Omar work order J2/J7-J10 host).

Frozen base + a JointEngramBank whose contribution is injected at mid-band layers
via forward hooks. The gate is set once per (query, tau): the query embedding e(q)
is the mean input embedding over the timestamp-free query tokens; tau is supplied
by the system, never in the text. loss()/generate()/answer_logprob() run the base
with the gate active; route() exposes p_sem, p_time, g for the evaluation matrix;
force= drives J7 oracle-value training.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .config import EngramConfig
from .model_e3_joint import JointEngramBank


class JointEngramQwen:
    def __init__(self, cfg: EngramConfig, data, device: str = "cuda"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.cfg, self.device, self.data = cfg, device, data
        self.tok = AutoTokenizer.from_pretrained(cfg.base_model, trust_remote_code=True)
        self.base = AutoModelForCausalLM.from_pretrained(
            cfg.base_model, dtype=torch.bfloat16, trust_remote_code=True)
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.base.to(device)
        d = self.base.config.hidden_size

        self._layers = self.base.model.layers
        self.e3_layers = list(cfg.e2_layers)                       # reuse the mid-band choice
        self.layer_pos = {gl: i for i, gl in enumerate(self.e3_layers)}
        self.bank = JointEngramBank(d, len(self.e3_layers), data.units, data.n_attr).to(device)
        self._init_semantic_keys()                                 # warm-start c_a from paraphrase embeddings
        self._hooks = []
        self._install()

    @torch.no_grad()
    def _init_semantic_keys(self):
        emb = self.base.get_input_embeddings()
        for a in range(self.data.n_attr):
            vecs = []
            for q in self.data.queries(a, "train"):
                ids = self.tok(q, return_tensors="pt").input_ids.to(self.device)
                vecs.append(emb(ids)[0].mean(0).float())
            self.bank.c[a] = torch.stack(vecs).mean(0)

    def _install(self):
        for gl in self.e3_layers:
            pos = self.layer_pos[gl]

            def mk(pos):
                def hook(module, args, output):
                    if self.bank._g is None:
                        return output
                    h = output[0] if isinstance(output, tuple) else output
                    h2 = self.bank(h.float(), pos).to(h.dtype)
                    return (h2,) + output[1:] if isinstance(output, tuple) else h2
                return hook
            self._hooks.append(self._layers[gl].register_forward_hook(mk(pos)))

    def parameters(self):
        return self.bank.parameters()

    @torch.no_grad()
    def _e_q(self, query: str):
        emb = self.base.get_input_embeddings()
        ids = self.tok(query, return_tensors="pt").input_ids.to(self.device)
        return emb(ids)[0].mean(0).float()

    def _set_route(self, query, tau, force=None):
        if force is not None:
            self.bank.force(force)
        else:
            self.bank.set_gate(self._e_q(query), tau)

    def _logits(self, ids):
        return self.base(input_ids=ids, return_dict=True).logits

    def loss(self, query: str, answer: str, tau: float, force=None) -> torch.Tensor:
        self._set_route(query, tau, force=force)
        ids = self.tok(query + answer, return_tensors="pt").input_ids.to(self.device)
        plen = self.tok(query, return_tensors="pt").input_ids.shape[1]
        logits = self._logits(ids)
        lbl = ids[:, 1:].clone()
        lbl[:, : plen - 1] = -100
        return F.cross_entropy(logits[0, :-1].float(), lbl[0], ignore_index=-100)

    @torch.no_grad()
    def answer_logprob(self, query: str, answer: str, tau: float, force=None) -> float:
        self._set_route(query, tau, force=force)
        ids = self.tok(query + answer, return_tensors="pt").input_ids.to(self.device)
        plen = self.tok(query, return_tensors="pt").input_ids.shape[1]
        logits = self._logits(ids)
        lp = F.log_softmax(logits[0, :-1].float(), dim=-1)
        tot = 0.0
        for pos in range(plen - 1, ids.shape[1] - 1):
            tot += lp[pos, ids[0, pos + 1]].item()
        return tot

    @torch.no_grad()
    def generate(self, query: str, tau: float, max_new: int = 12, force=None) -> str:
        self._set_route(query, tau, force=force)
        ids = self.tok(query, return_tensors="pt").input_ids.to(self.device)
        newline = self.tok("\n", add_special_tokens=False).input_ids
        cur = ids
        for _ in range(max_new):
            tid = self._logits(cur)[0, -1].argmax().item()
            if tid == self.tok.eos_token_id or (newline and tid in newline):
                break
            cur = torch.cat([cur, torch.tensor([[tid]], device=self.device)], dim=1)
        return self.tok.decode(cur[0, ids.shape[1]:], skip_special_tokens=True).strip()

    @torch.no_grad()
    def route(self, query: str, tau: float):
        """Return (p_sem[n_attr], p_time[n_units], g[n_units]) for the evaluation matrix."""
        return self.bank.gate(self._e_q(query), tau)
