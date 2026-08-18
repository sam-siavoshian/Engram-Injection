"""E2 Engram Bank: per-fact weight units with a time-keyed gate (PROPOSAL 4.2).

Each memory is one unit i: a FROZEN key k_i = chi(t_i), a rank-1 value pair
(u_i, v_i) per mid-band layer, and a shared gate. At layer l the bank adds

    delta_h = sum_i  g_i * (u_i . h) * v_i

with gate (MATH Prop 3, learned diagonal metric m on the time-interaction term)

    g_i = sigmoid( w . [ h_mean, chi_now, k_i, m (*) (chi_now (*) k_i) ] ).

Two properties this module is built to guarantee:
  - EXACT DELETION (MATH Prop 4): in dense mode, removing unit j changes the
    output by exactly its own term and touches no other. This is the
    right-to-be-forgotten primitive. Unit-tested bit-exact on CPU.
  - decay: an optional prior multiplies g_i by exp(-(tau_now - t_i)/lambda).

top_k is an efficiency mode (only the k highest-gated units contribute); it
trades the exactness guarantee for speed, so deletion exactness is defined and
tested in dense mode. Standalone nn.Module (no Qwen dependency) so the core
math is testable without a GPU; Qwen integration wraps forward() in layer hooks.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class EngramBank(nn.Module):
    def __init__(self, d_model: int, n_layers: int, d_chi: int = 31,
                 capacity: int = 256, decay_lambda: float | None = None):
        super().__init__()
        self.d_model, self.n_layers, self.d_chi = d_model, n_layers, d_chi
        self.capacity = capacity
        self.decay_lambda = decay_lambda
        # unit stores (pre-allocated; `alive` masks which slots are real)
        self.register_buffer("keys", torch.zeros(capacity, d_chi))     # frozen chi(t_i) (time key)
        self.register_buffer("content_keys", torch.zeros(capacity, d_model))  # frozen content key
        self.register_buffer("t_write", torch.zeros(capacity))         # for decay
        self.register_buffer("alive", torch.zeros(capacity, dtype=torch.bool))
        self.content_route = False     # when True, route by content-key similarity (for recall/forgetting)
        self._forced_unit = None       # set by EngramE2 per query: the content-selected unit index
        # LoRA-style init: U small-random, V zero. At init the contribution is
        # exactly zero (V=0, identity), but gradient flows to V (coef = g*(h.u) != 0
        # since U != 0), then to U. Both-zero would give a dead zero gradient.
        self.U = nn.Parameter(torch.randn(capacity, n_layers, d_model) * 0.02)
        self.V = nn.Parameter(torch.zeros(capacity, n_layers, d_model))
        # gate: linear over [h_mean(d), chi_now(31), k(31), metric*(chi_now*k)(31)]
        self.gate = nn.Linear(d_model + 3 * d_chi, 1)
        self.metric = nn.Parameter(torch.ones(d_chi))                  # learned diagonal m (Prop 3)

    def n_alive(self) -> int:
        return int(self.alive.sum())

    def write_key(self, i: int, key: torch.Tensor, t_write: float,
                  u: torch.Tensor | None = None, v: torch.Tensor | None = None):
        with torch.no_grad():
            self.keys[i] = key
            self.t_write[i] = t_write
            self.alive[i] = True
            if u is not None:
                self.U[i].copy_(u)
            if v is not None:
                self.V[i].copy_(v)

    def delete(self, i: int):
        """Exact removal: zero EVERY trace of the unit and mark dead. In dense mode
        the output change is exactly this unit's term (MATH Prop 4).

        For the right-to-be-forgotten guarantee, deletion must leave no residue: the
        values (U, V), the time key, the content key (which encodes what the memory
        was about), and the write time are all zeroed. Leaving the content key would
        let an adversary recover the semantic fingerprint of a deleted memory."""
        with torch.no_grad():
            self.alive[i] = False
            self.U[i].zero_()
            self.V[i].zero_()
            self.keys[i].zero_()
            self.content_keys[i].zero_()
            self.t_write[i] = 0.0

    def gate_values(self, h_mean: torch.Tensor, chi_now: torch.Tensor,
                    top_k: int | None = None) -> torch.Tensor:
        """Per-unit gate g_i in [0,1], zero for dead units. (capacity,)

        content_route=True routes by cosine similarity between the query's h_mean and
        each unit's frozen content key, selecting the single best unit (hard top-1).
        This gives clean per-fact addressing, so deleting other units cannot affect a
        retained fact (its own unit is still its top match). Used for recall/forgetting.
        The learned time gate is used for the temporal story instead.
        """
        if self.content_route:
            # Route decided once per query by EngramE2 (content match); same unit at
            # every layer. One-hot, masked by alive so a deleted unit never fires.
            g = torch.zeros(self.capacity, device=self.U.device)
            u = self._forced_unit
            if u is not None and bool(self.alive[u]):
                g[u] = 1.0
            return g
        n = self.capacity
        interact = self.metric[None, :] * (chi_now[None, :] * self.keys)   # (n, d_chi)
        feats = torch.cat([h_mean.expand(n, -1), chi_now.expand(n, -1), self.keys, interact], dim=1)
        g = torch.sigmoid(self.gate(feats)).squeeze(-1)                    # (n,)
        g = g * self.alive.float()
        if top_k is not None and top_k < int(self.alive.sum()):
            thresh = torch.topk(g, top_k).values.min()
            g = g * (g >= thresh).float()
        return g

    def apply_decay(self, g: torch.Tensor, tau_now: float) -> torch.Tensor:
        if not self.decay_lambda:
            return g
        age = torch.clamp(tau_now - self.t_write, min=0.0)
        return g * torch.exp(-age / self.decay_lambda)

    def forward(self, h: torch.Tensor, layer: int, chi_now: torch.Tensor,
                tau_now: float = 0.0, top_k: int | None = None) -> torch.Tensor:
        """h: (..., d_model) at decoder `layer`. Adds the gated engram contribution."""
        h_mean = h.reshape(-1, self.d_model).mean(0)
        g = self.gate_values(h_mean, chi_now, top_k=top_k)
        g = self.apply_decay(g, tau_now)
        u_l, v_l = self.U[:, layer, :], self.V[:, layer, :]               # (n, d)
        coef = g * (h @ u_l.T)                                            # (..., n)
        delta = coef @ v_l                                               # (..., d)
        return h + delta
