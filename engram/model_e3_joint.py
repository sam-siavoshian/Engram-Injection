"""E3 Joint Engram Bank: factorized semantic x temporal routing (Omar work order J1-J2).

One unified bank whose units are indexed by (attribute a, version v). A single gate

    g_{a,v}(q, tau) = p_sem(a | q) * p_time(v | a, tau)

routes a TIMESTAMP-FREE query q to the right attribute (semantic) and the
system clock tau to the version valid at that time (temporal), factorized:

    p_sem(a | q)     = softmax_a( cos(e(q), c_a) / T_s )                 over attributes
    r_{a,v}(tau)     = w_t . [ chi(tau), chi(t0), chi(t1),
                               chi(tau)*chi(t0), chi(tau)*chi(t1) ]
    p_time(v | a,tau)= softmax_{v in V_a}( r_{a,v} / T_t )               within attribute a

Layer update (rank-1 values per mid-band layer):

    h <- h + sum_{a,v} g_{a,v} (u_{a,v} . h) v_{a,v}

Deletion (J1): removing a version or an attribute zeroes its values, keys,
validity boundaries and alive mask, and the softmaxes renormalize over the
survivors, so retained memories are untouched (exact in dense mode).

Pure torch, no Qwen dependency, so the gate math is CPU-unit-testable (J3).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .chrono import encode

D_CHI = 31
T_END_INF = 100.0 * 365.0 * 86400.0     # finite sentinel for the last version's +inf boundary


class JointEngramBank(nn.Module):
    def __init__(self, d_model: int, n_layers: int, units, n_attr: int, d_chi: int = D_CHI):
        """units: list of (attr_id, ver_id, t_start, t_end). n_attr: number of attributes."""
        super().__init__()
        self.d_model, self.n_layers, self.d_chi = d_model, n_layers, d_chi
        self.n_units, self.n_attr = len(units), n_attr

        attr_id = torch.tensor([u[0] for u in units], dtype=torch.long)
        ver_id = torch.tensor([u[1] for u in units], dtype=torch.long)
        t0 = torch.tensor([float(u[2]) for u in units])
        t1 = torch.tensor([min(float(u[3]), T_END_INF) for u in units])
        self.register_buffer("attr_id", attr_id)
        self.register_buffer("ver_id", ver_id)
        self.register_buffer("t0", t0)
        self.register_buffer("t1", t1)
        def _chi(x):
            return torch.as_tensor(encode(float(x)), dtype=torch.float32)
        self.register_buffer("chi0", torch.stack([_chi(x) for x in t0]))   # (n_units, d_chi)
        self.register_buffer("chi1", torch.stack([_chi(x) for x in t1]))
        self.register_buffer("alive", torch.ones(self.n_units, dtype=torch.bool))

        # rank-1 values per layer: U small-random (nonzero so grad flows), V zero (zero contribution at init)
        self.U = nn.Parameter(torch.randn(self.n_units, n_layers, d_model) * 0.02)
        self.V = nn.Parameter(torch.zeros(self.n_units, n_layers, d_model))
        # semantic keys c_a (one per attribute) and temporal readout w_t; learned temperatures
        self.c = nn.Parameter(torch.randn(n_attr, d_model) * 0.02)
        # temporal readout: MLP over the chi features PLUS raw normalized (tau, t0, t1). The chi
        # sin/cos features encode nearness-to-boundary, not interval interior, so a chi-only head
        # (Eq 2) stalls at ~random. The 3 raw-time scalars make "t0 <= tau < t1" a simple threshold
        # the MLP can express and generalize across attributes. (Deviation from Eq 2, flagged.)
        self.w_t = nn.Sequential(nn.Linear(5 * d_chi + 3, 64), nn.GELU(), nn.Linear(64, 1))
        self._t_scale = 400.0 * 86400.0                # normalization window for raw-time features
        self.log_Ts = nn.Parameter(torch.zeros(()))   # T_s = exp(log_Ts)
        self.log_Tt = nn.Parameter(torch.zeros(()))
        self._g = None                                 # cached gate for the current (q, tau)

    # ---- routing ----------------------------------------------------------
    def _p_sem(self, e_q):
        """p_sem(a|q) over attributes that still have an alive unit. (n_attr,)"""
        s = F.cosine_similarity(e_q[None, :], self.c, dim=1)        # (n_attr,)
        attr_alive = torch.zeros(self.n_attr, dtype=torch.bool, device=s.device)
        attr_alive[self.attr_id[self.alive]] = True
        s = s.masked_fill(~attr_alive, float("-inf"))
        return F.softmax(s / self.log_Ts.exp().clamp(min=1e-3), dim=0)

    def _temporal_feats(self, tau):
        ct = torch.as_tensor(encode(float(tau)), dtype=torch.float32, device=self.chi0.device)  # (d_chi,)
        ct = ct[None, :].expand(self.n_units, -1)
        S = self._t_scale
        rtau = torch.full((self.n_units, 1), min(float(tau), T_END_INF) / S, device=self.chi0.device)
        rt0 = (self.t0 / S).clamp(-1.0, 2.0)[:, None]
        rt1 = (self.t1 / S).clamp(-1.0, 2.0)[:, None]                    # last version t1=inf -> capped at 2.0
        return torch.cat([ct, self.chi0, self.chi1, ct * self.chi0, ct * self.chi1, rtau, rt0, rt1], dim=1)

    def _p_time(self, tau):
        """p_time(v|a,tau): softmax over versions within each attribute. (n_units,)"""
        r = self.w_t(self._temporal_feats(tau)).squeeze(-1)        # (n_units,)
        r = r.masked_fill(~self.alive, float("-inf"))
        Tt = self.log_Tt.exp().clamp(min=1e-3)
        p = torch.zeros_like(r)
        for a in range(self.n_attr):
            m = (self.attr_id == a) & self.alive
            if m.any():
                p[m] = F.softmax(r[m] / Tt, dim=0)
        return p

    def gate(self, e_q, tau):
        """Factorized joint gate g_{a,v} and its two factors. Returns (g, p_sem, p_time)."""
        p_sem = self._p_sem(e_q)                                    # (n_attr,)
        p_time = self._p_time(tau)                                  # (n_units,)
        g = p_sem[self.attr_id] * p_time                           # (n_units,)
        g = g * self.alive.float()
        return g, p_sem, p_time

    def set_gate(self, e_q, tau):
        self._g, self._p_sem_cache, self._p_time_cache = self.gate(e_q, tau)
        return self._g

    def force(self, unit_idx):
        """Oracle route (J7): one-hot gate on a single unit, bypassing the learned routing."""
        g = torch.zeros(self.n_units, device=self.U.device)
        if unit_idx is not None and bool(self.alive[unit_idx]):
            g[unit_idx] = 1.0
        self._g = g
        return g

    def unit_index(self, attr_id: int, ver_id: int) -> int:
        for i in range(self.n_units):
            if int(self.attr_id[i]) == attr_id and int(self.ver_id[i]) == ver_id:
                return i
        return -1

    # ---- deletion (J1) ----------------------------------------------------
    def _wipe(self, idx):
        with torch.no_grad():
            for i in idx:
                self.alive[i] = False
                self.U[i].zero_(); self.V[i].zero_()
                self.chi0[i].zero_(); self.chi1[i].zero_()
                self.t0[i] = 0.0; self.t1[i] = 0.0

    def delete_version(self, attr_id: int, ver_id: int):
        idx = [i for i in range(self.n_units) if int(self.attr_id[i]) == attr_id and int(self.ver_id[i]) == ver_id]
        self._wipe(idx)

    def delete_attribute(self, attr_id: int):
        idx = [i for i in range(self.n_units) if int(self.attr_id[i]) == attr_id]
        self._wipe(idx)
        with torch.no_grad():
            self.c[attr_id].zero_()                                 # wipe the semantic fingerprint too

    # ---- layer update -----------------------------------------------------
    def forward(self, h, layer):
        """Add the gated rank-1 contribution using the cached gate. h: (..., d_model)."""
        if self._g is None:
            return h
        u_l, v_l = self.U[:, layer, :], self.V[:, layer, :]        # (n_units, d)
        coef = self._g * (h @ u_l.T)                              # (..., n_units)
        return h + coef @ v_l                                      # (..., d)
