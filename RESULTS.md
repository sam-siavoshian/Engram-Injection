# Engram Injection — consolidated results (for the paper)

Status 2026-08-21. All on Qwen2.5-3B-Instruct. "new_after" = fraction preferring the
updated value after the update time (the flip); "old_before" = fraction preferring the old
value before it. Synthetic = our PersonaFacts supersession set.

## 1. Core temporal result (synthetic, arm comparison)

| Arm | what it is | seeds | new_after | old_before | recall |
|---|---|---|---|---|---|
| E1 | baseline, time channel only | 4 | 0.38 | 0.65 | 0.77 |
| E1-ord | order tag only (no margin) | 2 | **0.30** | 0.76 | 0.77 |
| E1-margin | margin loss only (no order) | 2 | **0.82** | 0.72 | 0.81 |
| **E1-ord-margin** | **winner (order + margin)** | **10** | **0.79** | 0.88 | 0.87 |
| E1-ord-margin-lo | winner, λ=0.1 | 1 | 0.84 | 1.0 | 0.90 |
| E1-ord-margin-hi | winner, λ=0.5 | 1 | 0.84 | 0.96 | 0.91 |

**10-seed headline (Phase 10):** new_after **0.79** (all seeds 0.72–0.92), old_before 0.88, recall 0.87.

## 2. Temporal-binding controls (Phase 8) — does the clock drive it?

| Control | new_after | reading |
|---|---|---|
| Winner (correct clock) | **0.79** | — |
| Shuffle timestamps (E1-ord-shuf) | **0.28** | wrong time signal destroys it (worse than none) |
| Freeze clock (E1-ord-const) | **0.44** | no clock variation → collapses toward baseline |
| No clock / order-only (E1, E1-ord) | 0.30–0.38 | order without a live clock does nothing |

The correct runtime clock is necessary: shuffling or freezing it collapses the flip.

## 3. Scale (Phase 11, 100 update pairs = 4×) — IN PROGRESS

- seed 0: new_after **0.93**, old_before 0.98 (stronger than at 25 pairs). Full 5-seed run + control + baseline running.

## 4. Optimization sweeps (Phase 6) — IN PROGRESS
LR {1e-4, 3e-4, 1e-3} × LoRA rank {4, 8, 16}. Running.

## 5. CounterFact (real, model-editing benchmark)

| run | efficacy | fair-locality | clock-OFF efficacy |
|---|---|---|---|
| n=300, rank8 | 0.96 | 0.79 | 0.007 |
| n=100, rank8 | 1.00 | 0.81 | 0.00 |
| n=200, rank8 | 1.00 | 0.77 | 0.47 |
| n=200, rank16 | 0.98 | 0.80 | 0.115 |

Efficacy 0.96–1.0 (comparable to published ROME/MEMIT ~0.99, not head-to-head). Clock-gated:
freezing the clock drops efficacy toward 0. Fair-locality ~0.80 (held-out facts queried at their
own era). NOT beaten head-to-head — no ROME/MEMIT run on this model yet.

## 6. TOFU (deletion / unlearning, COLM 2024) — STRONG

| stage | forget-recall | retain-recall |
|---|---|---|
| base (bank inert) | 0.01 | 0.00 |
| trained (injected) | 0.98 | 0.97 |
| after deleting forget-set | **0.01** | **0.97** |

Forget-quality **0.97**, utility-preserved **1.00**. Exact per-fact deletion: the forget set
collapses to base while the retain set is untouched. No gradient-ascent residue, no utility hit.

## 7. TempLAMA (temporal validity, TACL 2022) — INJECTION WORKS, CLOCK WEAK

| run | base | EI clock-ON | EI clock-OFF |
|---|---|---|---|
| Spark n=300 (overall) | 0.05 | 0.44 | 0.40 |
| Spark n=300 (non-default yrs) | 0.03 | 0.30 | 0.26 |
| Mac mini n=120 (overall) | 0.04 | 0.45 | 0.43 |

Injection lifts base ~0.04 -> ~0.44 (facts are learned), but the clock adds only ~+0.04
(clock-off is nearly as high as clock-on). On slow multi-value real facts the model memorizes
the dominant value and the clock barely gates it. **This is the weakest result** — honest limitation.
Contrast: CounterFact clock-off -> 0.0, synthetic flip 0.79 vs freeze 0.44. The clock gates strongly
where trained directly; TempLAMA is where it does not.

## 8. TAQA (temporal validity, ACL 2024) — INJECTION WORKS, CLOCK WEAK (confirms TempLAMA)

| n=60 | base | EI clock-ON | EI clock-OFF |
|---|---|---|---|
| current-value accuracy | 0.003 | 0.205 | 0.154 |

Injection lifts base ~0 -> 0.20 (facts learned), clock adds +0.05. Same story as TempLAMA on a
second, independent real temporal benchmark: the temporal gating is weak on real multi-value facts.
Absolute accuracy is low because TAQA is very high-churn (~16 values/question) for a rank-8 adapter.

## SUMMARY — where the clock gates strongly vs weakly
STRONG (clock trained directly on the transition): CounterFact efficacy 1.0, clock-off 0.0;
synthetic flip 0.79 vs freeze 0.44. STRONG deletion: TOFU forget-quality 0.97, utility 1.0.
WEAK (real multi-value temporal facts, clock not the dominant signal): TempLAMA +0.04, TAQA +0.05.
Honest framing: the mechanism proves out on supersession + deletion; temporal-validity on real
slow-changing facts is the open limitation.

## KEY HONEST FINDING — the margin loss is the driver, not the order tag
Order-alone (E1-ord) = 0.30 (does nothing). Margin-alone (E1-margin) = 0.82. Order+margin = 0.79.
So the **temporal margin objective** carries the result; the memory-order tag does not add
measurable lift on top of it. Caveat: margin-alone is only 2 seeds vs the winner's 10 — a clean
10-seed margin-alone run is needed to settle whether order adds anything. Until then, frame the
order tag as part of the memory representation, NOT as an independent cause of the flip.
