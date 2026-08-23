# Joint semantic-temporal routing (Omar work order J1-J13) — outcome

**Verdict: gap remains OPEN.** The unified factorized gate does not clear the acceptance
criteria. Per the work order, the paper keeps the scoped statement (semantic addressing,
temporal conditioning, and deletion demonstrated in separate configs; unified end-to-end
routing not yet validated).

Note: this is a *second, harder* experiment. It does NOT affect the first work order — the
10-seed temporal flip (0.79) the paper's temporal claim rests on stands.

## What was built (all committed, all runs on Qwen2.5-3B)
- Factorized bank `g_{a,v} = p_sem(a|q) · p_time(v|a,τ)` (`engram/model_e3_joint.py`)
- **J3 unit tests PASS**: semantic route, temporal route, joint mass = 1, exact deletion (5e-8)
- 8-attribute dataset (4 versioned ×3), held-out paraphrase + temporal splits (`engram/data/joint_facts.py`)
- Staged training (oracle → semantic → temporal → joint) + full eval matrix + ablations + deletion (`scripts/joint_run.py`)

## Results (best of several training regimes)

| criterion | required | achieved |
|---|---|---|
| semantic top-1 | ≥0.95 | **0.94** (near) |
| **temporal top-1** | ≥0.90 | **0.42** (stuck) |
| joint (a,v) | ≥0.85 | 0.35 |
| answer EM | ≥0.85 | 0.35 |
| clock-shift | ≥0.90 | 0.0 |
| deletion (deleted recall / retain drop) | ≤0.10 / ≤0.02 | **0.0 / ~0** ✅ |

**Semantic routing and deletion work. Temporal routing is the blocker.**

## What was tried on the temporal head (all failed to generalize)
1. **More training** — J9 up to 800 steps: temporal 0.42 → 0.42 (no change; not under-fitting).
2. **Linear → MLP head** (Eq 2's linear w_t): 0.42.
3. **Raw-normalized-time features** added to the MLP (rτ, rt0, rt1): 0.42 in the full experiment, though this exact head **passes the isolated 1-attribute unit test at 0.9999**.
4. **Skip J10** (rule out joint-loss corrupting the head): still 0.42 right after J9.

Signal: `shuffled_time` joint (0.31–0.48) ≥ `full` (0.28–0.35) — the trained temporal head is
no better than a shuffled clock.

## Diagnosis (actionable)
The isolated temporal mechanism works (unit test), but the **shared** temporal head does not learn
a general `t0 ≤ τ < t1` rule across 4 different interval sets from the limited training times, and it
does not generalize to held-out interior time bands. Likely causes: (a) the 155 χ sin/cos features
dilute the 3 raw-time signals; (b) one shared head must fit all attributes' boundaries from sparse
samples. Candidate directions (Omar's call): drop/bottleneck the χ features so raw time dominates;
per-attribute temporal parameters; or an explicit interval-membership feature `(τ-t0)`, `(t1-τ)`.
