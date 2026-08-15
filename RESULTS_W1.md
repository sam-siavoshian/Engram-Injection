# W1 Results (first real runs)

Spark GB10, Qwen2.5-3B-Instruct, PersonaFacts-100, 2026-08-15. These are early, underpowered numbers from a 400-step / batch-16 pass (64 epochs). Not publication runs. Recorded honestly, series norm.

## Headline

| arm | recall@100 | T-CONF current (after) | T-CONF prior (before) | clock-shift flips |
|---|---|---|---|---|
| E1 (channel on) | 0.92 | 3/5 | 3/5 | **3/5** |
| A1 (channel zeroed) | 0.90 | 3/5 | 2/5 | **0/5** |

## What is real

1. **Facts live in the weights.** E1 recalls 92 of 100 facts from the adapter alone, zero facts in the prompt. Baseline before the batching fix was 0.03 (single-example SGD was chasing, not accumulating). Batching 16 episodes per step + lr 3e-4 fixed it.
2. **The clock produces behavior the no-clock arm cannot.** As query time crosses an update ("favorite color: blue -> forest green"), E1 changes its answer 3/5 times; A1 changes it 0/5 times. A1 has no clock, so its answer is frozen regardless of when you ask. That flip gap is the thesis mechanism in miniature.
3. **alpha behaves as designed.** E1's chrono gate wakes from zero-init and settles at norm ~0.13; A1's stays exactly 0.0 the whole run (no channel = no gradient to the gate). Clean control.
4. **Resume is bitwise** (separate test): a crashed run reproduces an uninterrupted one to the bit.

## What is NOT yet shown (honest gaps)

1. **Underpowered.** 5 update pairs, one seed, 400 steps. The 3/5-vs-0/5 flip result is directional, not significant. W2 scales pairs, seeds, and steps for a real delta with CIs.
2. **Current-value alone does not isolate the channel.** Both arms hit 3/5 on "what is it now", because "newest value" is guessable from training text ("Actually X now"). The discriminating probe is the prior-time / clock-shift query, exactly BENCHMARKS mechanism 2. The code validated that benchmark design choice: build the temporal metric on clock-shift, never on current-value.
3. **Recall 0.92 < H1 target 0.95.** Expected at 64 epochs; more steps should close it.
4. **Generations were rambly** (fixed after these runs: decoding now stops at newline). Re-run will give cleaner spans and likely higher matched scores.

## Immediate W2 actions this implies

- Grow PersonaFacts update/contradiction pairs from 5 to ~25 so the flip metric has power.
- Add the full ChronoRecall-125 harness (T-REL, T-ORD gap curve, T-AGE), not just T-CONF.
- 3 seeds, longer training (2-4k steps), paired bootstrap on the E1-vs-A1 flip delta.
- Constrained decoding (done) + exact-match + judge for linking QA.

## Repro

    python scripts/train_e1.py --arm E1 --seed 0 --steps 400
    python scripts/train_e1.py --arm A1 --seed 0 --steps 400
    python scripts/compare_arms.py        # prior-time + clock-shift comparison

Config hash E1 = f394a6ef224a1c8c. Checkpoints under runs/<arm>/0/.
