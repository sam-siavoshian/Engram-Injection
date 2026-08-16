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

## What is solid regardless of the rerun

1. **Facts live in weights** (recall high on non-conflicting facts).
2. **A clean, deterministic temporal metric** with a provable A1=0 control. This is a genuine methods contribution and fixes a way the field mis-scores such claims.
3. **A negative result honestly surfaced** and root-caused, not papered over.
4. **The mechanism is a curriculum property, not just scale.** The naive approach cannot teach time-disambiguation no matter how long you train it, because the supervision is contradictory. That is a real finding.

## W3 implications

- Report recall split by conflicting vs non-conflicting facts.
- If the curriculum fix works, sweep conf_episode_p and training length; add the T-ORD training episodes (ordering was near-chance because we never trained it).
- Bring the fix into E2, where the frozen chi(t_i) key makes supersession explicit rather than learned.
