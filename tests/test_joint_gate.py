"""J3 deterministic unit tests for the factorized joint gate (CPU, no Qwen).

(i)  changing query semantics changes the selected attribute (tau fixed)
(ii) changing only tau changes the selected version (query fixed)
(iii) joint mass sums to one
(iv) in dense mode, deletion changes the output by exactly the deleted unit's term
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from engram.model_e3_joint import JointEngramBank

DAY = 86400.0


def _bank(d=8, n_layers=1):
    # 2 attributes; attr 0 has 2 versions (disjoint intervals), attr 1 has 1 version
    units = [
        (0, 0, 0 * DAY, 100 * DAY),      # attr0 v0
        (0, 1, 100 * DAY, 1e18),         # attr0 v1 (last -> +inf)
        (1, 0, 0 * DAY, 1e18),           # attr1 v0
    ]
    return JointEngramBank(d_model=d, n_layers=n_layers, units=units, n_attr=2)


def test_semantic_routing():
    torch.manual_seed(0)
    b = _bank()
    with torch.no_grad():                                 # orthogonal semantic keys
        b.c[0] = torch.tensor([1.0, 0, 0, 0, 0, 0, 0, 0])
        b.c[1] = torch.tensor([0, 1.0, 0, 0, 0, 0, 0, 0])
    tau = 50 * DAY
    _, ps0, _ = b.gate(b.c[0].clone(), tau)               # query aligned to attr 0
    _, ps1, _ = b.gate(b.c[1].clone(), tau)               # query aligned to attr 1
    assert ps0.argmax().item() == 0, ps0
    assert ps1.argmax().item() == 1, ps1
    print("(i) semantic routing OK:", ps0.tolist(), ps1.tolist())


def test_temporal_routing():
    torch.manual_seed(0)
    b = _bank()
    # calibrate the temporal readout so version 0 wins inside [0,100d), version 1 after
    opt = torch.optim.Adam(list(b.w_t.parameters()) + [b.log_Tt], lr=0.05)
    idx0 = [i for i in range(b.n_units) if int(b.attr_id[i]) == 0]     # the two attr-0 versions
    for _ in range(600):
        opt.zero_grad()
        loss = 0.0
        for tau, gold in [(50 * DAY, 0), (60 * DAY, 0), (150 * DAY, 1), (400 * DAY, 1)]:
            pt = b._p_time(tau)[idx0]
            loss = loss - torch.log(pt[gold] + 1e-9)
        loss.backward(); opt.step()
    early = b._p_time(50 * DAY)[idx0]
    late = b._p_time(300 * DAY)[idx0]
    assert early.argmax().item() == 0, early
    assert late.argmax().item() == 1, late
    print("(ii) temporal routing OK: early", early.tolist(), "late", late.tolist())


def test_joint_mass_sums_to_one():
    torch.manual_seed(0)
    b = _bank()
    g, ps, pt = b.gate(torch.randn(8), 50 * DAY)
    assert abs(g.sum().item() - 1.0) < 1e-5, g.sum().item()
    print("(iii) joint mass sums to one:", round(g.sum().item(), 6))


def test_deletion_exact():
    torch.manual_seed(0)
    b = _bank()
    with torch.no_grad():                                 # give units nonzero values
        b.V += torch.randn_like(b.V) * 0.1
    h = torch.randn(1, 8)
    b.set_gate(torch.randn(8), 50 * DAY)                  # fix the gate (do NOT recompute after delete)
    before = b.forward(h, 0).clone()
    j = 0                                                  # exact contribution of unit j at this gate
    term_j = (b._g[j] * (h @ b.U[j, 0]) )[..., None] * b.V[j, 0][None, :]
    b._wipe([j])                                           # zero unit j's values (gate stays cached)
    after = b.forward(h, 0)
    diff = (before - after)
    assert torch.allclose(diff, term_j, atol=1e-5), (diff, term_j)
    print("(iv) deletion exact: max|diff - term_j| =", (diff - term_j).abs().max().item())


if __name__ == "__main__":
    test_semantic_routing()
    test_temporal_routing()
    test_joint_mass_sums_to_one()
    test_deletion_exact()
    print("\nALL J3 UNIT TESTS PASSED")
