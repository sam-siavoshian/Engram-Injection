# Engram Injection — TODO / Roadmap

Status as of 2026-08-20.

## Where we are (proven)
- Facts recalled from weights: 0.92–0.96.
- **Temporal flip WORKS and replicates:** order + margin loss → prefers-new-after **0.80 across 10 seeds** (0.72–0.92), old-before ~0.9. Baseline (time only) was 0.24.
- **Clock-ablation control passes:** freeze the clock → flip dies (0.24). Proves the runtime clock drives it, not a memorized number.
- Exact forgetting (delete → 0.0, no residue). Efficiency: 407× fewer tokens, flat VRAM.
- Scale test (100 update pairs) running now.

All on **Qwen2.5-3B-Instruct**, synthetic PersonaFacts data.

## 1. PALM (NeurIPS 2026 workshop) — deadline Aug 24, 11:59pm AoE
- [ ] Fold the new temporal result (the flip + 10-seed + control) into the paper — it changes the headline from "shifts but doesn't flip" to "learns a clock-driven state transition that flips, replicated, with the clock-ablation proof."
- [ ] Cut paper to 9 pages (proofs → appendix, E2 → a paragraph).
- [ ] Anonymize fully for double-blind (author block, links, acknowledgments, the github URL in ref [1]).
- [ ] Ref [1] (Chronometric Injection / paper 1): cite as **manuscript in progress** (per Amir; arXiv hold is out of our hands).
- [ ] 200-word abstract, lead with deletion + cost + the flip.

## 2. Standard benchmarks to BEAT (researched, prioritized)
The gap to NeurIPS-main is empirical breadth: real standard benchmarks + published-method
comparisons, not our own synthetic PersonaFacts. Ranked shortlist:

**LIVE STATUS (2026-08-20):**
- **TAQA** — harness built (`scripts/taqa_run.py`), running on Spark seed 0; seed 1 queued. Real Wikipedia facts, current-value-by-year, base vs clock-on vs clock-off.
- **TempLAMA** — harness built (`scripts/templama_run.py`), running on Mac mini (MPS, n=150) + Spark queue (n=300 ×2 seeds + time-only ablation). Real Wikidata facts; reports NON-DEFAULT-year accuracy (where the clock overrides the static answer).
- **CounterFact** — harness built (`scripts/counterfact_run.py`), queued on Spark. Reframed as time-gated supersession: efficacy + pre-state gate + locality, all logprob-scored (fast).
- Compute: Spark (GB10) = workhorse via `scripts/bench_queue.sh` (one job at a time, full speed). Mac mini (M4/MPS) = ~15× slower, carries one small benchmark in parallel (cross-hardware replication). Scale test dropped (flip already 10-seed replicated).
- **Still to build:** TOFU (deletion), LongMemEval (memory + judge), Cartridges cost writeup.


1. **LongMemEval** (ICLR 2025, arXiv 2410.10813) — **MOST IMPORTANT, a reviewer will ask by name.**
   The assistant-memory standard, with native **knowledge-update** AND **temporal-reasoning** subsets
   (= our claims 2+3 in one dataset). Metric: QA accuracy, GPT-4o judge. Beat: long-context GPT-4o
   ~60–64%; position vs memory systems EverMemOS ~83%, Zep ~71%. Work: MEDIUM (~1–2 wk: build the
   weight-injection harness + wire an LLM judge). Caveat: built for in-context memory; injecting the
   haystack into weights is a fair adaptation but document it.
   - [ ] Run LongMemEval-S (~115K tok / 50 sessions), report the knowledge-update + temporal subsets.

2. **TOFU** (COLM 2024, arXiv 2401.06121) — the credible backbone for the **deletion** claim (4).
   Metric: Forget-Quality (KS-test vs a retain-only model) × Model-Utility. Beat: GA / NPO baselines
   (OpenUnlearning harness). Work: MEDIUM (~1 wk). Nothing else makes "exact deletion" believable to a
   reviewer.
   - [ ] Port unlearning baselines + the retain-model KS test; run forget-1/5/10%.

3. **TAQA "Set the Clock"** (ACL 2024, arXiv 2402.16797) + **TimeQA** (NeurIPS 2021, arXiv 2108.06314)
   — clean, on-target **temporal validity** (current value at time T) on REAL world facts. Metric:
   accuracy-by-year / EM, exact-match, **no judge needed**. Work: **EASY (a few days, public data).**
   Add **TDBench** (arXiv 2508.02045) for the 2026 "time-accuracy" metric if time allows.
   - [ ] **← This is the one cheap enough to attempt BEFORE PALM.** Inject TAQA time-scoped facts as
     engrams, eval current-value at target years.

4. **Cost story via the Cartridges protocol** (arXiv 2506.06266) — table-stakes for claim 5. Report
   accuracy at matched quality vs full-context and vs RAG, + peak KV memory / throughput /
   tokens-per-query. Work: EASY–MEDIUM (instrument our own runs; folds into the LongMemEval run).
   - [ ] Accuracy-vs-token-budget curve vs in-context and RAG-at-matched-retrieval.

5. **(depth) CounterFact locality + MQuAKE-T** (arXiv 2202.05262 / 2305.14795) — reframe supersession
   in the model-editing community's metrics (edit-success + locality + temporal ripple), pre-empts the
   "is this just knowledge editing?" reviewer. Work: EASY–MEDIUM via EasyEdit.

**Honest cuts (do NOT target):** WMDP (wrong deletion semantics); LoCoMo (noisy, contested numbers,
only 10 conversations) = weak secondary; Test-of-Time / TempReason test temporal *reasoning* not
value-validity = related-work only.

**Rule (Sam):** if there's a standard benchmark, we run it and we beat it. **TAQA is the one to try
before PALM; the rest are the NeurIPS push.**

## 3. NeurIPS/ICLR-main roadmap (after PALM, ~2–4 weeks)
- [ ] Run the winner (order + margin) on a **7B** and one **other model family** — show it generalizes beyond 3B.
- [ ] The Section-2 benchmarks (LongMemEval first), head-to-head vs published methods (Titans, MEGa, Cartridges).
- [ ] Nail the "we trained the margin metric" positioning (the clock-ablation control is the defense).
- [ ] Full 10-seed final across all curricula; the remaining work-order phases (boundary sampling, LR/capacity sweeps).

## 4. Work-order remainder (Omar) — lower priority
- [ ] Phase 3 boundary-sampling curricula (B2/B3/B4). Skipped; margin loss solved the flip a better way.
- [ ] Phase 6 LR / duration / LoRA-capacity sweeps.
- [ ] Phase 11 scale — running (100 pairs).
