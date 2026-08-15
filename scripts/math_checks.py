"""Numerical checks for the Engram Injection math backbone (paper 3).

Six checks, N1-N6. N1-N5 are pure numpy analyses of the v15 chronometric
encoding chi(tau). N6 is a small torch toy isolating FiLM vs additive
conditioning. CPU only, runs in under two minutes.
"""
import numpy as np

TS = np.array([2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096, 16384, 65536, 86400, 604800], dtype=np.float64)
DAY = 86400.0
RNG = np.random.default_rng(0)


def chi(tau):
    tau = np.atleast_1d(np.asarray(tau, dtype=np.float64))
    x = tau[:, None] / TS[None, :]
    return np.concatenate([np.sin(x), np.cos(x), np.log1p(tau)[:, None]], axis=1)  # (n, 31)


def chi_sc(tau):
    return chi(tau)[:, :30]  # sin/cos block only


print("=" * 60)
print("N1: relative-age computability (Prop 1, rotation bilinearity)")
tq = RNG.uniform(0, 200 * DAY, 10000)
ti = RNG.uniform(0, 200 * DAY, 10000)
delta = np.abs(tq - ti)
err_max = 0.0
for k in range(15):
    a, b = tq / TS[k], ti / TS[k]
    sin_d = np.sin(a) * np.cos(b) - np.cos(a) * np.sin(b)   # bilinear in (chi_k(tq), chi_k(ti))
    cos_d = np.cos(a) * np.cos(b) + np.sin(a) * np.sin(b)
    err = max(np.abs(sin_d - np.sin((tq - ti) / TS[k])).max(),
              np.abs(cos_d - np.cos((tq - ti) / TS[k])).max())
    err_max = max(err_max, err)
print(f"  max reconstruction error of chi_k(tq - ti) over 10k pairs, 15 scales: {err_max:.2e}")

print("=" * 60)
print("N2: injectivity floor: ||chi(tau0+D)-chi(tau0)|| at D = 1 s and 60 s")
for tau0, name in [(3600, "1 hour"), (DAY, "1 day"), (7 * DAY, "1 week"), (30 * DAY, "30 days"), (90 * DAY, "90 days")]:
    d1 = np.linalg.norm(chi(tau0 + 1.0) - chi(tau0))
    d60 = np.linalg.norm(chi(tau0 + 60.0) - chi(tau0))
    print(f"  tau0 = {name:>8}: dist(1s) = {d1:.3f}   dist(60s) = {d60:.3f}")
print("  (analytic per-scale bands go in MATH.md: scale k is unambiguous for Delta < pi*T_k)")

print("=" * 60)
print("N3: aliasing scan, min ||chi(t1)-chi(t2)|| with |t1-t2| > 1 day, 180-day window")
t1 = RNG.uniform(0, 180 * DAY, 3000)
t2 = RNG.uniform(0, 180 * DAY, 6000)
C1, C2 = chi(t1), chi(t2)
best = (np.inf, 0, 0)
for i in range(0, 3000, 300):
    block = C1[i:i + 300]
    dist = np.linalg.norm(block[:, None, :] - C2[None, :, :], axis=2)
    gap = np.abs(t1[i:i + 300, None] - t2[None, :])
    dist[gap < DAY] = np.inf
    j = np.unravel_index(np.argmin(dist), dist.shape)
    if dist[j] < best[0]:
        best = (dist[j], t1[i + j[0]], t2[j[1]])
d_sc = np.linalg.norm(chi_sc(np.array([best[1]])) - chi_sc(np.array([best[2]])))
print(f"  min full-chi distance: {best[0]:.4f}  between {best[1]/DAY:.2f} d and {best[2]/DAY:.2f} d")
print(f"  sin/cos-only distance for that pair: {d_sc:.4f}  (log1p contribution: {best[0]-d_sc:+.4f})")

print("=" * 60)
print("N4: temporal similarity kernel K(Delta) = sum_k cos(Delta/T_k), peak/sidelobes")
dg = np.unique(np.round(np.logspace(0, np.log10(180 * DAY), 20000)))
K = np.cos(dg[:, None] / TS[None, :]).sum(axis=1)
half = np.argmax(K <= 7.5)
print(f"  K(0) = 15; half-height width: Delta = {dg[half]:.0f} s ({dg[half]/60:.1f} min)")
sign = np.sign(K)
zero_idx = np.argmax(sign <= 0)
seg = K[zero_idx:]
order = np.argsort(seg)[::-1][:2000]
picks, taken = [], []
for o in order:
    d_val = dg[zero_idx + o]
    if all(abs(np.log(d_val / t)) > 0.4 for t in taken):
        picks.append((d_val, seg[o])); taken.append(d_val)
    if len(picks) == 3:
        break
for d_val, k_val in picks:
    print(f"  sidelobe: K = {k_val:5.2f} at Delta = {d_val:>10.0f} s ({d_val/DAY:.3f} d)")

print("=" * 60)
print("N5: decoding the DAY-SCALE PHASE of the age Delta. linear vs 4-feature bilinear")
n = 20000
tq = RNG.uniform(0, 180 * DAY, n)
ti = tq * RNG.uniform(0, 1, n)
delta5 = tq - ti
A, B = chi(tq), chi(ti)
Xlin = np.concatenate([A, B], axis=1)
k_day = 13  # T_k = 86400
a, b = tq / TS[k_day], ti / TS[k_day]
Xbil4 = np.stack([np.sin(a) * np.sin(b), np.sin(a) * np.cos(b),
                  np.cos(a) * np.sin(b), np.cos(a) * np.cos(b)], axis=1)


def ridge_r2(X, y, lam=1e-3):
    tr = slice(0, 15000); te = slice(15000, None)
    Xm, Xs = X[tr].mean(0), X[tr].std(0) + 1e-9
    Z = (X - Xm) / Xs
    w = np.linalg.solve(Z[tr].T @ Z[tr] + lam * np.eye(Z.shape[1]), Z[tr].T @ (y[tr] - y[tr].mean()))
    p = Z[te] @ w + y[tr].mean()
    return 1 - ((y[te] - p) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum()


for name5, y5 in [("sin(Delta/1d)", np.sin(delta5 / TS[k_day])), ("cos(Delta/1d)", np.cos(delta5 / TS[k_day]))]:
    r_lin = ridge_r2(Xlin, y5)
    r_bil = ridge_r2(Xbil4, y5)
    print(f"  target {name5}:  linear concat (62 feats) R^2 = {r_lin:.4f}   bilinear day-block (4 feats) R^2 = {r_bil:.6f}")
print("  coarse age note: log1p(Delta) IS partly linear-decodable via the log dims (coarse-fine split)")

print("=" * 60)
print("N6: FiLM vs additive conditioning, torch toy, linear + 1-hidden readouts")
import torch
import torch.nn as nn

torch.manual_seed(0)
NF, DIM, NB = 50, 64, 5
facts = torch.randn(NF, DIM)
t_i = torch.rand(NF) * 170 * DAY


def make_batch(n):
    idx = torch.randint(0, NF, (n,))
    tqq = t_i[idx] + torch.rand(n) * 10 * DAY + 60.0
    dlt = tqq - t_i[idx]
    band = torch.bucketize(dlt, torch.tensor([3600.0, DAY, 3 * DAY, 7 * DAY]))
    c = torch.tensor(chi(tqq.numpy()), dtype=torch.float32)
    return facts[idx], c, band


class Cond(nn.Module):
    def __init__(self, mode, hidden):
        super().__init__()
        self.mode = mode
        self.gam = nn.Linear(31, DIM)
        self.bet = nn.Linear(31, DIM)
        self.head = (nn.Sequential(nn.Linear(DIM, 128), nn.ReLU(), nn.Linear(128, NB))
                     if hidden else nn.Linear(DIM, NB))

    def forward(self, h, c):
        z = h * self.gam(c) + self.bet(c) if self.mode == "film" else h + self.bet(c)
        return self.head(z)


for hidden in (False, True):
    row = []
    for mode in ("film", "additive"):
        net = Cond(mode, hidden)
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        for _ in range(1500):
            h, c, yb = make_batch(256)
            opt.zero_grad(); loss = nn.functional.cross_entropy(net(h, c), yb); loss.backward(); opt.step()
        with torch.no_grad():
            h, c, yb = make_batch(20000)
            acc = (net(h, c).argmax(1) == yb).float().mean().item()
        row.append(f"{mode}: {acc:.3f}")
    print(f"  readout={'1-hidden' if hidden else 'linear  '}  " + "   ".join(row) + f"   (chance = {1/NB:.3f})")

print("=" * 60)
print("DONE")
