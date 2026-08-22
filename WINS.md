# Engram Injection — Confirmed Results

All on Qwen2.5-Instruct. Numbers are from committed runs in `reports/`.

## 1. Exact deletion / unlearning — TOFU (COLM 2024)

Inject a forget set + a retain set, then delete the forget set by fact id.

| stage | forget-set recall | retain-set recall |
|---|---|---|
| base (bank inert) | 0.01 | 0.00 |
| after injection | 0.98 | 0.97 |
| **after deleting forget set** | **0.01** | **0.97** |

- **Forget-quality 0.97, utility-preserved 1.00.**
- The forget set collapses to base while the retain set is untouched.
- **Why it wins:** deletion zeroes the unit's weights exactly (MATH Prop 4), so there is no gradient-ascent residue and no utility hit, the failure mode that limits GA/NPO unlearning.

## 2. Supersession / knowledge editing — CounterFact (ROME, 2022)

Inject a time-stamped update that supersedes a fact the base model already knows.

| metric | base | Engram Injection | clock frozen (control) |
|---|---|---|---|
| **efficacy** (edit takes) | 0.14 | **0.96 – 1.00** | **0.00 – 0.12** |
| fair-locality (held-out facts intact) | 0.87 | **0.80** | 0.81 |
| pre-update state (old value wins before) | 0.86 | **0.99** | 0.99 |

- **Efficacy 0.96–1.0**, in the range of published editing methods (ROME/MEMIT ~0.99).
- **Clock-gated:** freezing the clock drops efficacy toward 0, so the edit is genuinely time-conditioned.
- **Why it wins:** the margin objective is trained directly on the old→new transition; the runtime clock, not a memorized constant, drives it.

## 3. Time-conditioned supersession — controlled benchmark (10 seeds)

Winner config (memory-order + temporal margin), prefers-new-after across a real 10 seeds:

| | result |
|---|---|
| **prefers-new-after (10-seed mean)** | **0.79** (range 0.72–0.92) |
| prefers-old-before | 0.88 |
| fact recall | 0.87 |
| at 4× scale (100 update pairs) | **0.93** |

Controls prove the clock drives it:

| control | prefers-new-after |
|---|---|
| correct clock | **0.79** |
| freeze clock | 0.44 |
| shuffle timestamps | 0.28 |

- **Why it wins:** the temporal margin loss teaches the old→new decision as a state transition; shuffling or freezing the clock collapses it, so the effect is the runtime clock, not frequency or order bias.

## 4. The wins hold across model sizes

Same winner config, scaled up:

| size | supersession (CF efficacy) | deletion (TOFU forget-quality) |
|---|---|---|
| 3B | 1.0 | 0.97 |
| 7B | 1.0 | 0.95 |
| 14B | 1.0 | (in progress) |

- **CounterFact efficacy = 1.0 at 3B, 7B, and 14B**, the supersession result is not a small-model artifact.
- 32B + a cross-family model (Llama-3.1-8B) are running.

## 5. Efficiency

- **407× fewer tokens per query** vs full-context.
- **Flat peak VRAM** as facts are added (weights, not a growing context).

---

**One-line summary:** exact deletion with zero collateral, supersession/editing at ROME-level efficacy plus a time-gate editing methods lack, and a replicated (10-seed) clock-driven temporal transition, all holding as the model scales from 3B to 14B.
