# EI Mathematical Backbone v1

Companion to PROPOSAL.md and BENCHMARKS.md. This is the math skeleton the paper hangs on: what prior work formalized, what papers 1-2 fixed, what EI adds from first principles, and the numerical checks that already ran. Notation matches the series (paper 1 source): elapsed seconds tau, encoding chi(tau), per-layer FiLM parameters gamma_l, beta_l, gate alpha_l.

Verification status: every claim marked [N#] was checked numerically on Spark, 2026-08-15, `scripts/math_checks.py`, log in `logs/math_checks.log`.

---

## 1. Prior work, reduced to its equations

The related-work section becomes sharp when each method is one line of math. These are the forms we build on or argue against.

**Linear associative memory** (Anderson 1972, Kohonen 1972). Store pairs {(k_i, v_i)} in one matrix: W = sum_i v_i k_i^T (Hebbian) or W = V K^+ (least squares). Recall W k_j = v_j is exact iff keys are linearly independent; capacity <= d_in pairs; interference = key overlap k_i^T k_j. Every weight-memory paper is a descendant of this.

**ROME / MEMIT** (Meng et al.). A fact edit is a rank-1 surgical solution of the associative equations: W' = W + (v* - W k*) (C^-1 k*)^T / (k*^T C^-1 k*), C = E[k k^T]. Time never appears.

**Fast weights** (Schmidhuber 1992; Ba et al. 2016). A_t = lambda A_{t-1} + eta h_t h_t^T. Recency exists only as exponential decay lambda; no clock.

**Titans** (2501.00663). Online memory as a module trained at test time: M_t = (1 - alpha_t) M_{t-1} - theta_t grad L(M; x_t), surprise-gated. Again decay, no timestamp.

**LoRA** (Hu et al.). Delta W = (alpha/r) B A. The storage substrate for E1.

**Prefix-style / Cartridges** (2506.06266). Trainable KV block Z: min_Z E_{(x,y)} L(y | x, Z). Context into parameters, no time key.

**MEGa** (2504.21239). Per-event adapters with semantic gating: W_eff = W + sum_i g_hat_i(x) Delta W_i, g_hat = normalized sim(e(x), e_i). Our E2 with chi keys reduces to MEGa when k_i is swapped for a content embedding; that is the E2-sem ablation.

**Fourier features / Time2Vec / NeRF encodings** (Rahimi-Recht; Kazemi 2019). gamma(tau) = [sin(omega_k tau), cos(omega_k tau)]_k is the feature map of a shift-invariant kernel K(Delta) = sum_k cos(omega_k Delta). Our chi phase block is exactly this family with hand-picked omega_k = 1/T_k, plus a log term. This connection does real work in Section 5.

**DiT / AdaLN-Zero** (2212.09748). The injection mechanism, verbatim, with diffusion timestep swapped for wall-clock time.

The gap in one sentence: associative memories have no clock, and time encodings have never keyed a weight-space memory. EI is the missing cross term.

## 2. The series' fixed math (papers 1 and 2)

**Encoding** (paper 1, Eq. 1-2):

    chi(tau) = [ sin(tau/T_1), cos(tau/T_1), ..., sin(tau/T_15), cos(tau/T_15), log1p(tau) ]  in R^31
    T = ( 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096, 16384, 65536, 86400, 604800 ) seconds

No 2*pi factor: the mathematical period of scale k is 2*pi*T_k.

**Injection** (paper 1, Eq. 3): at every decoder layer l except the last,

    gamma_l = W_l^gamma chi(tau) + b_l^gamma
    beta_l  = W_l^beta  chi(tau) + b_l^beta
    h'      = h + alpha_l . ( gamma_l . h + beta_l )        (elementwise; alpha_l zero-init)

**Trainables**: chrono projectors + LoRA r=8 on q/k/v/o + lm_head; base frozen. ChronoState (paper 2) reuses this stack and shows chi(tau) composes with symbolic state under supervision (0.9305 accuracy) but does not establish autonomous time tracking.

## 3. EI from first principles

**Objects.** Fact set F = {(f_i, t_i)}_{i=1..N}: text plus write time. Frozen base F_theta. Adapter phi. Conditioned model p_{theta,phi}(y | x; chi(tau)). Query time tau_q. Age of fact i at query time: Delta_i = tau_q - t_i.

**Target function.** Every question our benchmarks ask factors as

    answer(x, tau_q) = A( f_{i(x)}, Delta_{i(x)} )

content of the relevant fact, plus its age. Recall QA uses only the first argument. All five ChronoRecall families use the second. So the entire temporal-understanding claim reduces to one requirement:

> The network must compute Delta_i = tau_q - t_i, where tau_q arrives as chi(tau_q) through the channel and t_i exists only inside the weights.

Can it, and with what machinery? That is Proposition 1.

### Proposition 1 (relative age is bilinear)

For each scale k, write chi_k(tau) = (sin(tau/T_k), cos(tau/T_k)). Then there is a fixed bilinear map B_k with

    B_k( chi_k(tau_q), chi_k(t_i) ) = chi_k(tau_q - t_i).

*Proof.* Let a = tau_q/T_k, b = t_i/T_k. The angle-difference identities sin(a-b) = sin a cos b - cos a sin b and cos(a-b) = cos a cos b + sin a sin b are each bilinear in (chi_k(tau_q), chi_k(t_i)). Equivalently: chi_k lives on a circle, time shift is a rotation, and relative age is the group difference, computed by the rotation matrix R(-b) whose entries are linear in chi_k(t_i). QED.

Verified [N1]: reconstruction error 8.2e-10 over 10,000 random pairs, all 15 scales. Machine precision.

### Corollary 1 (FiLM is the right injector, additive is not)

The FiLM term gamma(chi) . h is a product of a chi-linear function with weight-stored content h. If the stored phase chi_k(t_i) lives in h-directions (which training can arrange), a single FiLM layer followed by a linear readout already exposes sin(Delta/T_k), cos(Delta/T_k), by Proposition 1. Additive injection h + W chi is separable: no product between chi and stored content forms in one layer, so a linear readout after it cannot represent age. Additive is not impossible, only expensive: downstream depth must synthesize the missing products.

Verified two ways:
- [N5] Ridge regression to the day-scale age phase sin(Delta/T_day): all 62 raw features linearly, R^2 = 0.003. The four bilinear products of the day-scale blocks, R^2 = 1.000000. The age signal exists exactly in the bilinear interaction and nowhere else.
- [N6] Torch toy, 50 stored facts, age-band classification. Linear readout: FiLM 0.928 vs additive 0.396 (chance 0.200). With one hidden layer both reach ~0.98, confirming "additive needs depth", not "additive is impossible".

This retroactively explains paper 1's empirical finding that the additive ablation underperforms FiLM, and it is a new, mechanistic reason to expect E1 to work at all.

### Proposition 2 (coarse-fine decomposition)

chi is a two-part code:

- **Fine (phases).** Scale k measures age with precision proportional to T_k (a phase error of 0.1 rad = 0.1 T_k seconds) but is unambiguous only for |Delta| < pi T_k. Largest scale: pi * 604800 s = 22.0 days. Jointly the incommensurate scales extend the unambiguous range beyond any single scale (Chinese-remainder style), but noise shrinks that in practice; we claim only the per-scale bands.
- **Coarse (log).** log1p(tau_q) - log1p(t_i) = log( (1+tau_q)/(1+t_i) ): a monotone ratio signal. Unbounded range, but sensitivity decays as Delta/(1+tau): ordering two old events with a small relative gap is where it thins out.

Per-scale band table (analytic):

| T_k | fine precision (0.1 rad) | unambiguous range (pi T_k) |
|---|---|---|
| 2 s | 0.2 s | 6.3 s |
| 64 s | 6.4 s | 3.4 min |
| 1024 s | 1.7 min | 54 min |
| 65536 s | 1.8 h | 2.4 d |
| 86400 s (day) | 2.4 h | 3.1 d |
| 604800 s (week) | 16.8 h | 22.0 d |

Consequences, all testable:
1. Within a 180-day window, any two facts >= 1 day apart stay well-separated. Verified [N3]: minimum chi distance over the window with |t1 - t2| > 1 day is 1.04, no near-aliases.
2. The encoding never collapses locally: distance 0.57 at Delta = 1 s, 3.7 at 60 s, uniform in tau_0 [N2].
3. T-ORD prediction: ordering accuracy should fall for pairs whose gap exceeds ~22 days while both facts are old enough that the log ratio is small. Inside our 180-day window the log term still separates (worst case Delta/tau >= 0.12 gives ratio signal ~0.11), so we predict good ordering in-window and a measurable cliff if the window is stretched to a year. Future-work note: a v16 encoder for lifelong memory should add month and year scales (T = 2.63e6, 3.15e7 s).

### Proposition 3 (the temporal kernel, and why E2 gates need a learned metric)

The phase block is the feature map of the stationary kernel

    K(Delta) = sum_{k=1..15} cos(Delta / T_k),

which is what a raw dot-product gate <chi(tau_q), chi(t_i)> computes. Numerically [N4]: peak K(0) = 15 with half-height width 66 seconds, and sidelobes of 13.3 at 1.8 h and 12.5 at 7.1 h and 14.3 h, i.e. 0.83-0.89 of peak height at harmonic lags.

Consequence: raw chi similarity is a coincidence detector (great at "same moment", 1-minute sharp), not a usable day-level retrieval kernel: the fast scales dominate and create near-peak sidelobes. Therefore the E2 gate must include a **learned diagonal metric** M over the 30 phase dims:

    K_M(Delta) = chi_sc(tau_q)^T M chi_sc(t_i) = sum_k m_k cos(Delta / T_k),   m_k >= 0,

which is a learned spectral reweighting: down-weight fast scales, and the kernel widens to whatever band the task needs (m concentrated on day+week scales gives a smooth multi-day recency kernel). This is a design change to E2, discovered by the math before any training run: the gate input stays [h_mean, chi(tau_now), k_i, chi(tau_now) . k_i] but the elementwise-product term carries the metric. Prediction: a gate stripped to raw similarity (m_k = 1 forced) shows T-REL confusions at the sidelobe lags (1.8 h, 7 h, 14 h). That is a falsifiable signature of the kernel story.

### Proposition 4 (exact deletion, E2)

E2's output at layer l is h + sum_i g_i v_i^l (u_i^l . h). Removing unit j changes the layer output by exactly g_j v_j^l (u_j^l . h) and touches no other term: deletion is exact by construction, with a computable bound ||change|| <= g_j ||v_j|| ||u_j|| ||h||. Monolithic E1 has no such guarantee; that asymmetry is a headline difference and is what M8 measures.

### Clock-shift coherence as group equivariance

Define the shift rho_delta acting on the encoding: on each phase block it is the rotation R(delta/T_k); on the log dim it is log1p(tau+delta), which is only approximately a shift (exact as tau >> delta). A model is *temporally grounded* iff its answers are equivariant:

    answer(x; rho_delta chi(tau)) = shift_delta [ answer(x; chi(tau)) ]

for age-typed answers. BENCHMARKS.md mechanism 2 (clock-shift coherence) is precisely an estimate of this equivariance defect. Text-timestamp systems (A2) have no group structure to be equivariant under; the test does not even apply to them. This gives the causal test a clean formal identity.

## 4. Objectives

**E1 (time-baked adapter):**

    min_phi  E_{i ~ F}  E_{tau_q ~ Q_i}  E_{(x,y) ~ D_i(tau_q)}  [ -log p_{theta,phi}( y | x; chi(tau_q) ) ]

D_i(tau_q) renders QA about f_i grounded at age tau_q - t_i; Q_i is the offset distribution with the held-out band B = [5 d, 9 d] excluded. t_i enters only through D_i: binding by correlation. Proposition 1 + Corollary 1 say the hypothesis class reachable by FiLM + LoRA contains the target function; the experiment asks whether SGD finds it.

**E2 (engram bank):** unit i has key buffer k_i = chi(t_i) (frozen), values (u_i^l, v_i^l) on layers 12-24, shared gate with learned metric (Prop 3). Write = fit unit i with gate forced open, then joint gate calibration:

    min_{u_i, v_i}  E_{(x,y) ~ D_i} [ -log p(y | x; chi(tau_q)) ]      (others frozen)
    then  min_{w, M}  E_{i, tau_q, (x,y)} [ -log p(y | ...) ] + lambda_s sum_i E[g_i]     (sparsity prior)

Optional decay prior: g_tilde_i = g_i * exp( -(tau_now - t_i)/lambda_d ), the note's forgetting lever, one parameter.

## 5. Capacity, interference, cost

**Rank budget (E1).** LoRA r=8 on 4 projections x 36 layers gives ~1,152 rank-1 association slots plus the head, ~9.58M params (measured). N=100 facts sits far under budget; N=1000 approaches the regime where slots are shared, which is why M6 exists. Scaling hypothesis to test: recall@N stays flat until N is within an order of magnitude of the slot count, then degrades smoothly.

**Interference metric.** For facts i, j define gradient overlap G_ij = <g_i, g_j> / (||g_i|| ||g_j||), g_i = grad_phi loss on fact i at convergence. Predict: recall errors at N=1000 concentrate on high-|G| pairs. Cheap to log during training, gives the paper a mechanism figure rather than a bare curve.

**Cost model.** Per conversation turn, prompt memory costs prefill compute c_pf * a * N (a = tokens/fact) and KV memory kv * a * N; EI costs 0 per turn and a one-time write W_N. Break-even turn count per fact:

    t* = W_1 / (c_pf * a)      (independent of N: both sides linear in N)

With smoke-test numbers (0.09 s/step) the write cost is seconds per fact, so t* is large at 3B scale for pure compute; the practical wins the paper should claim are TTFT, KV residency at scale, and the flat-vs-linear scaling in N, which is what M2/M9 measure. The formula goes in the paper so the claim is honest about where parametric memory pays and where it does not.

## 6. Numerical verification summary [scripts/math_checks.py]

| Check | Claim | Result |
|---|---|---|
| N1 | Prop 1 bilinear reconstruction of chi_k(Delta) | max error 8.2e-10 |
| N2 | Injectivity floor | dist 0.57 at 1 s, 3.7 at 60 s, uniform in tau_0 |
| N3 | No aliasing in 180-day window (gap > 1 d) | min distance 1.04 |
| N4 | Kernel K(Delta) peak/sidelobes | width 66 s; sidelobes 13.3 @ 1.8 h, 12.5 @ 7.1 h / 14.3 h |
| N5 | Age phase is bilinear-only | linear R^2 = 0.003 vs 4-feature bilinear R^2 = 1.000000 |
| N6 | FiLM vs additive under shallow readout | 0.928 vs 0.396 (linear readout); ~equal with hidden layer |

## 7. What the math already predicts for the benchmarks

1. FiLM injection beats additive on ChronoRecall under matched budgets (Corollary 1). An additive-injection arm is worth adding to the ablations if W2 has slack.
2. T-ORD accuracy vs gap-size curve: smooth, high in-window, with the failure zone pushed outside the 180-day design (Prop 2). Stretch-window probe = future work.
3. Raw-similarity E2 gates confuse lags at 1.8 h / 7 h / 14 h; metric-gated E2 does not (Prop 3).
4. Clock-shift coherence is an equivariance measurement and applies only to chi-conditioned arms (Section 3); A2 cannot pass or fail it, which itself is a result.
5. Deletion is exact for E2 and unguaranteed for E1 (Prop 4): M8 should show a categorical, not gradual, difference.

## 8. What the math does not establish

Honesty section, series norm. Proposition 1 shows the target function is representable, not that SGD finds it: binding-by-correlation (E1) remains an empirical bet. The capacity argument is a budget count, not a proof of non-interference. The kernel analysis fixes the gate architecture but not the learned metric's trainability. And nothing here claims autonomous time tracking: tau is still supplied by the system, exactly as papers 1-2 scoped it.
