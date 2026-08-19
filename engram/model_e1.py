"""E1 model wrapper: series QwenTime + arm-aware chi channel (PROPOSAL 4.1).

Builds a QwenTimeConfig from an EngramConfig and exposes a forward that honors
the arm flags. chi_channel=False (A1) bypasses injection entirely: LoRA still
trains, the clock never enters. The frozen 3B base is never in the optimizer.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from model.qwen_time import QwenTimeConfig, build_qwen_time
from .config import EngramConfig


class EngramE1:
    def __init__(self, cfg: EngramConfig, device: str = "cuda"):
        self.cfg = cfg
        qcfg = QwenTimeConfig(
            base_model_name=cfg.base_model,
            timescales=cfg.timescales,
            lora_rank=cfg.lora_rank,
            lora_targets=cfg.lora_targets,
            lora_lm_head=cfg.lora_lm_head,
            injection_type=cfg.inject,
            ordinal_tag=cfg.ordinal_tag,
            ordinal_dim=cfg.ordinal_dim,
        )
        self.qt = build_qwen_time(qcfg)
        self.qt.to(device)
        self.device = device
        self.tok = self.qt.tokenizer

    def parameters(self):
        return self.qt.parameters()

    def named_parameters(self):
        return self.qt.named_parameters()

    def state_dict(self):
        return self.qt.state_dict()

    def load_state_dict(self, sd, strict=False):
        return self.qt.load_state_dict(sd, strict=strict)

    def trainable_count(self) -> int:
        return sum(p.numel() for p in self.qt.parameters() if p.requires_grad)

    def _logits(self, ids: torch.Tensor, tau: float, use_chi: bool, version: float = 0.0):
        if use_chi:
            out = self.qt(ids, tau_t=tau, order=version)   # pushes chi (+order), hooks inject
            logits = out["logits"]
        else:
            # A1 path: empty chi stack -> hooks return output unchanged; LoRA still active
            out = self.qt.base(input_ids=ids, return_dict=True)
            logits = out.logits.squeeze(0) if ids.shape[0] == 1 else out.logits
        return logits.unsqueeze(0) if logits.dim() == 2 else logits

    def loss(self, prompt: str, answer: str, tau: float, version: float = 0.0) -> torch.Tensor:
        ids = self.tok(prompt + answer, return_tensors="pt").input_ids.to(self.device)
        plen = self.tok(prompt, return_tensors="pt").input_ids.shape[1]
        logits = self._logits(ids, tau, self.cfg.chi_channel, version)
        lbl = ids[:, 1:].clone()
        lbl[:, : plen - 1] = -100
        return F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)).float(),
                               lbl.reshape(-1), ignore_index=-100)

    @torch.no_grad()
    def answer_logprob(self, prompt: str, answer: str, tau: float, version: float = 0.0) -> float:
        """Total teacher-forced log-prob of `answer` tokens given prompt + chi(tau).
        Clean, deterministic scoring; no free generation. For A1 (no tau) this is
        identical across tau, so the before/after margin delta is exactly zero."""
        ids = self.tok(prompt + answer, return_tensors="pt").input_ids.to(self.device)
        plen = self.tok(prompt, return_tensors="pt").input_ids.shape[1]
        logits = self._logits(ids, tau, self.cfg.chi_channel, version)
        logp = torch.log_softmax(logits[0].float(), dim=-1)
        total = 0.0
        for pos in range(plen, ids.shape[1]):
            total += logp[pos - 1, ids[0, pos]].item()
        return total

    def answer_logprob_grad(self, prompt: str, answer: str, tau: float, version: float = 0.0):
        """Grad-enabled total log-prob of answer tokens, for the temporal-margin loss.
        Returns a scalar tensor (keeps the graph); do not wrap in no_grad."""
        ids = self.tok(prompt + answer, return_tensors="pt").input_ids.to(self.device)
        plen = self.tok(prompt, return_tensors="pt").input_ids.shape[1]
        logits = self._logits(ids, tau, self.cfg.chi_channel, version)
        logp = torch.log_softmax(logits[0].float(), dim=-1)
        total = logp.new_zeros(())
        for pos in range(plen, ids.shape[1]):
            total = total + logp[pos - 1, ids[0, pos]]
        return total

    def margin(self, question: str, new_ans: str, old_ans: str, tau: float, version: float = 0.0):
        """logP(new) - logP(old) at (tau, version), with grad. Positive = prefers new."""
        return (self.answer_logprob_grad(question, new_ans, tau, version)
                - self.answer_logprob_grad(question, old_ans, tau, version))

    @torch.no_grad()
    def generate(self, prompt: str, tau: float, max_new: int = 24,
                 stop_at_newline: bool = True, version: float = 0.0) -> str:
        ids = self.tok(prompt, return_tensors="pt").input_ids.to(self.device)
        # greedy decode with chi held at tau across the whole continuation
        cur = ids
        newline = self.tok("\n", add_special_tokens=False).input_ids
        for _ in range(max_new):
            logits = self._logits(cur, tau, self.cfg.chi_channel, version)
            nxt = logits[0, -1].argmax().view(1, 1)
            tid = nxt.item()
            # newline-stop keeps short fact answers clean; multi-line output (code)
            # must pass stop_at_newline=False.
            if tid == self.tok.eos_token_id or (stop_at_newline and newline and tid in newline):
                break
            cur = torch.cat([cur, nxt], dim=1)
        return self.tok.decode(cur[0, ids.shape[1]:], skip_special_tokens=True).strip()
