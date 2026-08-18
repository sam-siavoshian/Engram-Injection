"""E2 EngramBank tests (CPU, no Qwen). Proves the structural guarantees."""
import torch

from engram.model_e2 import EngramBank
from engram.chrono import encode, CHI_DIM

torch.manual_seed(0)
D, L, N = 32, 4, 12


def _bank(decay=None):
    b = EngramBank(D, L, d_chi=CHI_DIM, capacity=N, decay_lambda=decay)
    # install N units with real chi keys and random rank-1 pairs
    with torch.no_grad():
        for i in range(N):
            key = torch.tensor(encode(float((i + 1) * 3600)), dtype=torch.float32)
            b.write_key(i, key, t_write=float((i + 1) * 3600),
                        u=torch.randn(L, D) * 0.1, v=torch.randn(L, D) * 0.1)
        # small weights + positive bias so gates sit near 0.7 (open, not saturated)
        b.gate.weight.normal_(0, 0.02)
        b.gate.bias.fill_(1.0)
    return b


def test_unit_contributes():
    b = _bank()
    h = torch.randn(3, D)
    chi = torch.tensor(encode(5000.0), dtype=torch.float32)
    out = b.forward(h, layer=0, chi_now=chi)
    assert not torch.allclose(out, h), "bank should change the hidden state"


def test_exact_deletion_is_local():
    """MATH Prop 4: deleting a unit changes output by exactly its own term (dense)."""
    b = _bank()
    h = torch.randn(5, D)
    chi = torch.tensor(encode(5000.0), dtype=torch.float32)

    before = b.forward(h, layer=1, chi_now=chi).clone()
    # contribution of unit j alone, computed independently
    g = b.gate_values(h.mean(0), chi)
    j = 3
    u_j, v_j = b.U[j, 1], b.V[j, 1]
    term_j = (g[j] * (h @ u_j)).unsqueeze(-1) * v_j        # (5, D)

    b.delete(j)
    after = b.forward(h, layer=1, chi_now=chi)

    # after == before minus exactly unit j's term (bit-close), others untouched
    assert torch.allclose(before - term_j, after, atol=1e-5), "deletion not exactly local"
    assert b.alive[j].item() is False and b.n_alive() == N - 1


def test_deleted_unit_gone_from_gate():
    b = _bank()
    chi = torch.tensor(encode(5000.0), dtype=torch.float32)
    hm = torch.randn(D)
    b.delete(7)
    g = b.gate_values(hm, chi)
    assert g[7].item() == 0.0, "dead unit must have zero gate"


def test_deletion_leaves_no_residue():
    """Right-to-be-forgotten: deletion zeros every trace, including the content key."""
    b = _bank()
    b.content_keys[5] = torch.randn(D)      # simulate a content-addressed unit
    b.t_write[5] = 12345.0
    b.delete(5)
    assert b.U[5].abs().sum() == 0 and b.V[5].abs().sum() == 0
    assert b.keys[5].abs().sum() == 0 and b.content_keys[5].abs().sum() == 0
    assert b.t_write[5].item() == 0.0 and b.alive[5].item() is False


def test_topk_limits_active_units():
    b = _bank()
    chi = torch.tensor(encode(5000.0), dtype=torch.float32)
    hm = torch.randn(D)
    g = b.gate_values(hm, chi, top_k=3)
    assert int((g > 0).sum()) <= 3


def test_decay_downweights_old():
    b = _bank(decay=7 * 86400.0)
    chi = torch.tensor(encode(5000.0), dtype=torch.float32)
    hm = torch.randn(D)
    g = b.gate_values(hm, chi)
    g_now = b.apply_decay(g.clone(), tau_now=1000.0)         # near the oldest writes
    g_late = b.apply_decay(g.clone(), tau_now=200 * 86400.0)  # far future -> more decayed
    assert g_late.sum() < g_now.sum(), "decay should reduce total gate as time passes"


if __name__ == "__main__":
    import pytest, sys
    sys.exit(pytest.main([__file__, "-q"]))
