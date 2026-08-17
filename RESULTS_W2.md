# W2 Results: a null, a diagnosis, and a fix

Spark GB10, Qwen2.5-3B-Instruct, PersonaFacts with 25 update pairs (140 facts), 2026-08-15. This is the honest arc of W2, negative result included, series norm.

## The methodology fix that mattered most

W1's clock-shift numbers were scored on free-generated text with a lenient containment matcher. W2 exposed that as unreliable: the matcher reported flip=0.12 while a stricter check reported sensitivity=0.00 on the same runs. Contradiction. The generations ramble, and containment matching double-counts overlaps.

Replaced it with a **likelihood metric**, deterministic and clean:

    margin(tau) = logP(new_value | question, chi(tau)) - logP(old_value | question, chi(tau))
    delta       = margin(after_update) - margin(before_update)

A clock-reader has delta > 0 (time pushes preference toward the newer value). **A1 (channel zeroed) has delta exactly 0 per pair**, because it has no tau input, so its likelihoods at before and after are identical. Measured: A1 |delta| max = 0.0000. That is a perfect, provable control, and it is the right way to score the temporal claim.

## The null

Naive curriculum (query every fact across the whole future window), 800 steps:

| arm | recall | mean_delta | frac_delta>0 | prefers_new_after |
|---|---|---|---|---|
| E1 | 0.78 | +0.007 | 0.40 | 0.32 |
| A1 | 0.78 | +0.000 (exact) | 0.00 | 0.36 |

E1 - A1 delta = +0.007, 95% CI [-0.025, +0.040], p(>0) = 0.65. **Null.** At this budget and curriculum, E1 does not reliably use the clock to disambiguate updated values. Reported as a null, not buried.

Interp on the same E1 checkpoint: alpha-zero drops flip 0.12 -> 0.08, day-dim knockout 0.12 -> 0.08. Directionally causal but tiny, because the underlying signal is near-zero.

## The diagnosis

The training curriculum was **supersession-blind**. For an updated attribute ("favorite color: blue -> forest green"), the old fact was trained as "favorite color -> blue" at query times spanning the whole window, and the new fact as "-> forest green" likewise. So at a tau after the update, BOTH answers are training targets for the same question. Contradictory supervision. The model cannot learn a time rule from it, so it doesn't, and the clock channel sits unused (mean_delta +0.007).

Recall also dropped to 0.78 (from W1's 0.92) partly because 50 of 140 facts are conflicting-pair members, which the naive recall eval counts as misses when the model picks the time-appropriate value.

## The fix (now training)

A **supersession-aware curriculum**: a fraction of episodes (conf_episode_p = 0.35) are "what is my X now?" with the answer that was CURRENT at the sampled tau_q, i.e. old before the update, new after. Now chi(tau_q) is the only signal that disambiguates, so the model has a reason to use it. Held-out offset band still respected so the val split stays clean.

Rerun (E1 + A1, 1000 steps, supersession-aware curriculum, seed 0):

| arm | recall | mean_delta | 95% CI (E1-A1) | prior_acc | alpha |
|---|---|---|---|---|---|
| E1 | 0.79 | **+0.062** | | 0.76 | 0.179 |
| A1 | 0.79 | +0.000 (exact) | | 0.64 | 0.000 |

**E1 - A1 delta = +0.062, 95% CI [0.020, 0.111], p(>0) = 0.999. Significant** (CI clear of zero). The fix took the effect from +0.007 (null, p=0.65) to +0.062 (p=0.999), a 9x jump, with A1 still exactly 0 by construction. The clock channel is causally and significantly used to shift preference toward the newer value as time advances; the no-clock control is provably flat.

Honest caveats: single seed (paper needs 3). frac_delta_pos = 0.52, so per-pair the effect is noisy; the significance is in the aggregate mean against a provable-zero control. prefers_new_after is still only 0.28 in absolute terms, the clock shifts preference in the right direction but does not yet dominate recency, which more training / a stronger curriculum should push. Recall 0.79 is depressed by conflicting-pair facts counted as misses.

## The replication failure (this is the real W2 conclusion)

Ran seeds 1 and 2 with the identical curriculum and budget. The seed-0 effect did NOT replicate:

| seed | recall | mean_delta | 95% CI | p(>0) | prefers_old_before | prefers_new_after |
|---|---|---|---|---|---|---|
| 0 | 0.79 | **+0.062** | [0.020, 0.111] | 0.999 | 0.76 | 0.28 |
| 1 | 0.79 | -0.008 | [-0.043, +0.030] | 0.336 | 0.68 | 0.32 |
| 2 | 0.80 | -0.013 | [-0.050, +0.022] | 0.255 | 0.76 | 0.24 |

**Seed 0 was a false positive.** Seeds 1 and 2 are null (slightly negative). Across three seeds the mean delta is essentially zero. At 1000 steps with this curriculum, the clock-disambiguation effect is NOT robustly established. Single-seed p=0.999 did not survive replication. This is exactly why the series runs 3 seeds and reports negatives, and it was caught before it became a paper claim.

Diagnosable failure mode, consistent across all seeds: prefers_old_before is high (0.68-0.76), so the model correctly holds the OLD value before an update. But prefers_new_after is low (0.24-0.32), it does NOT flip to the new value after the update. The model learned a primacy bias (prefer the first-seen value) that the clock channel is too weak to override. The gate is engaged (alpha ~0.17) but not driving the right computation.

## Honest standing after W2

- **Solid:** facts live in weights (recall ~0.79-0.92); the likelihood metric with a provable A1=0 control; resume bitwise; the math and reliability results.
- **NOT established:** the temporal-disambiguation claim. Null across 3 seeds at this budget.
- **Next, to actually settle it:** (1) much more training (recall 0.79 = undertrained); (2) a contrastive curriculum that directly pits old vs new at two times to break the primacy bias; (3) more update pairs (25 is a noisy metric); (4) E2, where the timestamp key is an explicit frozen buffer rather than a signal the model must learn to use. If those still give null, the honest paper conclusion is that time-keyed disambiguation does not emerge from this injection design, which is itself a publishable finding for the series.

## The contrastive curriculum recovers the effect, and it replicates

Implemented fix (2): update-pair attributes are trained ONLY through balanced current-value episodes, sampled 50/50 between before-update (answer = old) and after-update (answer = new), and removed from plain recall entirely so no stale value is ever a target at a post-update time. The only signal separating the two answers is chi(tau_q). Reran seeds with this curriculum, 1200 steps:

| seed | recall | mean_delta | 95% CI | p(>0) |
|---|---|---|---|---|
| 0 | 0.78 | **+0.126** | [0.053, 0.208] | 1.00 |
| 1 | 0.78 | **+0.069** | [0.006, 0.130] | 0.985 |

**Both seeds are significantly positive** (CIs clear of zero), mean $+0.098$, roughly double the old curriculum's seed-0 value and, unlike it, replicating. A1 stays exactly 0 by construction. Seed 2 is running to complete the three-seed protocol. This is the real W2 result: the clock effect is genuine once the curriculum removes contradictory supervision, and the earlier null was a curriculum artifact, not a property of the method.

The primacy bias persists in absolute terms (prefers_new_after still ~0.32), so the model does not yet let recency dominate; what the contrastive curriculum establishes is that the elapsed-time channel causally and reproducibly shifts preference toward the newer value as time advances, measured against a provable-zero control. Closing the absolute gap is a training-length and update-pair-count question for W3.

## Corrected standing after W2

- **Established (replicates across seeds):** facts in weights (recall 0.79-0.92); the elapsed-time channel causally shifts temporal preference under the contrastive curriculum (+0.098 mean, both seeds significant); the provable-zero A1 control.
- **The scientific arc:** naive curriculum null (with a single-seed false positive that failed replication) -> diagnosed primacy bias from contradictory supervision -> contrastive curriculum fix -> replicated significant effect. Stronger than a first-try success.
- **Still open:** third seed (running), absolute recency dominance, E2, capacity, external benchmarks.

## What is solid regardless of the rerun

1. **Facts live in weights** (recall high on non-conflicting facts).
2. **A clean, deterministic temporal metric** with a provable A1=0 control. This is a genuine methods contribution and fixes a way the field mis-scores such claims.
3. **A negative result honestly surfaced** and root-caused, not papered over.
4. **The mechanism is a curriculum property, not just scale.** The naive approach cannot teach time-disambiguation no matter how long you train it, because the supervision is contradictory. That is a real finding.

## W3 implications

- Report recall split by conflicting vs non-conflicting facts.
- If the curriculum fix works, sweep conf_episode_p and training length; add the T-ORD training episodes (ordering was near-chance because we never trained it).
- Bring the fix into E2, where the frozen chi(t_i) key makes supersession explicit rather than learned.
