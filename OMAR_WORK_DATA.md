# Omar's Work — Complete Data

Both work orders, all numbers. On Qwen2.5-3B-Instruct unless noted. Synthetic PersonaFacts.
"new_after" = fraction preferring the updated value after the update time (the flip);
"old_before" = fraction preferring the old value before it.

---

# Work Order 1 — Temporal Validity (11 phases) — PASSED

## Headline: 10-seed final (winner = E1-ord-margin, order tag + temporal margin loss)

| metric | value |
|---|---|
| **prefers-new-after (10 seeds)** | **0.79** (range 0.72–0.92) |
| prefers-old-before | 0.88 |
| recall | 0.87 |

## Arm comparison — what drives the result

| arm | seeds | new_after | old_before | recall | note |
|---|---|---|---|---|---|
| E1 (baseline, time channel only) | 4 | 0.38 | 0.65 | 0.77 | |
| E1-ord (order tag only) | 2 | 0.30 | 0.76 | 0.77 | order alone does nothing |
| E1-margin (margin loss only) | 2 | 0.82 | 0.72 | 0.81 | **margin is the driver** |
| **E1-ord-margin (winner)** | **10** | **0.79** | **0.88** | **0.87** | order + margin |

**Finding:** the temporal margin loss carries the result; the order tag adds no measurable lift
(margin-alone 0.82 ≈ order+margin 0.79). Frame the order tag as part of the memory encoding,
not an independent cause.

## Phase 8 — temporal-binding controls (the clock drives it)

| control | new_after |
|---|---|
| correct clock (winner) | **0.79** |
| freeze clock (E1-ord-const) | 0.44 |
| shuffle timestamps (E1-ord-shuf) | 0.28 |
| no clock / order-only | 0.30–0.38 |

Shuffling or freezing the clock collapses the flip → it is the runtime clock, not frequency/order bias.

## Phase 11 — scale (100 update pairs = 4×)

| | seeds | new_after | old_before | recall |
|---|---|---|---|---|
| **winner @100 pairs** | 5 | **0.948** | 0.99 | 0.945 |
| baseline @100 pairs | 2 | 0.675 | 0.38 | 0.63 |

**The flip gets STRONGER at 4× scale (0.79 → 0.948).**

## Phase 6 — sweeps

| lever | value | new_after |
|---|---|---|
| LR | 1e-4 | 0.68 |
| LR | 3e-4 (default) | 0.79 |
| LR | 1e-3 | **0.88** |
| LoRA rank | 4 | 0.76 |
| LoRA rank | 8 (default) | 0.79 |
| LoRA rank | 16 | 0.76 |

Higher LR (1e-3) helps; rank is insensitive around 8.

## Bonus — the result holds across model sizes

| size | flip (new_after) | recall |
|---|---|---|
| 3B | 0.813 | 0.89 |
| 7B | 0.76 | 0.85 |
| 14B | 0.747 | 0.86 |

Plus deletion (TOFU forget-quality) and supersession (CounterFact efficacy) hold: CF = **1.0 at 3B/7B/14B**,
TOFU forget-quality 0.97 (3B) / 0.95 (7B).

**Success criterion: met** (δ positive every seed, mean δ ≫ +0.092, old-before dominates, new-after
dominates, shuffle/freeze collapse it, recall strong).

---

# Work Order 2 — Joint Semantic-Temporal Routing (J1–J13) — GAP OPEN

Unified factorized gate `g_{a,v} = p_sem(a|q) · p_time(v|a,τ)` on one model. Fully built + run.

## Results (best of several training regimes)

| criterion | required | achieved | |
|---|---|---|---|
| semantic top-1 | ≥0.95 | 0.94 | near |
| **temporal top-1** | ≥0.90 | **0.42** | ❌ stuck |
| joint (a,v) | ≥0.85 | 0.35 | ❌ |
| answer EM | ≥0.85 | 0.35 | ❌ |
| clock-shift | ≥0.90 | 0.0 | ❌ |
| deletion (deleted recall / retain drop) | ≤0.10 / ≤0.02 | 0.0 / ~0 | ✅ |

**Semantic routing and deletion work. Temporal routing is the blocker.**

## J3 unit tests: PASS
semantic route, temporal route, joint mass = 1.0, exact deletion (5e-8). The isolated mechanism is correct.

## Temporal-head fixes tried (all failed to generalize in the full experiment)
1. more J9 training (up to 800 steps): 0.42 → 0.42
2. linear → MLP head: 0.42
3. + raw-normalized-time features (passes the 1-attribute unit test at 0.9999): 0.42
4. skip J10 (rule out joint-loss corruption): 0.42 right after J9

`shuffled_time` joint ≥ `full` joint → the trained temporal head is no better than a shuffled clock.

## Diagnosis (Omar's architecture call)
The shared temporal head cannot learn a general `t0 ≤ τ < t1` rule across 4 different interval sets
from limited training times, and does not generalize to held-out interior time bands. Candidate
directions: bottleneck/drop the χ features so raw time dominates; per-attribute temporal parameters;
or explicit interval features `(τ − t0)`, `(t1 − τ)`.

## Verdict
Per the work order, the paper keeps the **scoped statement**: semantic addressing, temporal
conditioning, and local deletion are implemented and demonstrated in separate configurations;
unified semantic-temporal routing is not yet validated end to end.

---

**Files:** `reports/w2_multiseed_*.json` (work order 1), `reports/joint_routing.json` (work order 2),
`RESULTS.md`, `WINS.md`, `JOINT_OUTCOME.md`. Code: `engram/model_e1.py`, `engram/model_e2_qwen.py`,
`engram/model_e3_joint.py`, `scripts/run_seeds.py`, `scripts/joint_run.py`.
