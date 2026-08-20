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

## 2. Standard benchmarks to BEAT (the real-world legs)
The gap to NeurIPS-main is empirical breadth: real, standard benchmarks + published-method comparisons, not our own synthetic setup. Target list (SOTA numbers being researched, will fill in):

### A. Long-term / interactive memory (the primary category)
- [ ] **LongMemEval** (Wu et al., ICLR 2025, arXiv 2410.10813) — long-term interactive memory, INCLUDES knowledge updates. **Most important; a reviewer will ask for this.** Each session = an engram keyed by its timestamp.
- [ ] **LoCoMo** (Maharana et al., ACL 2024, arXiv 2402.17753) — very long-term conversational memory. Comparability anchor.
- [ ] PersonaMem / others — TBD from research.

### B. Temporal reasoning / knowledge-updating-over-time
- [ ] **Test of Time** and/or TempReason / TimeQA / TemporalWiki — the "which value is current at time T" case. TBD which is standard + runnable.

### C. Machine unlearning (for the exact-deletion claim)
- [ ] **TOFU / MUSE** or the model-editing benchmarks (CounterFact, MQuAKE) — to make the forgetting claim standard, not just our synthetic demo.

### D. Efficiency comparison
- [ ] Report the cost win against the **Cartridges** protocol (38.6× memory, 26.4× throughput vs in-context) as the published bar.

**Rule (Sam):** if there's a standard benchmark, we run it and we beat it. If any lands before PALM, add it to the submission.

## 3. NeurIPS/ICLR-main roadmap (after PALM, ~2–4 weeks)
- [ ] Run the winner (order + margin) on a **7B** and one **other model family** — show it generalizes beyond 3B.
- [ ] The Section-2 benchmarks (LongMemEval first), head-to-head vs published methods (Titans, MEGa, Cartridges).
- [ ] Nail the "we trained the margin metric" positioning (the clock-ablation control is the defense).
- [ ] Full 10-seed final across all curricula; the remaining work-order phases (boundary sampling, LR/capacity sweeps).

## 4. Work-order remainder (Omar) — lower priority
- [ ] Phase 3 boundary-sampling curricula (B2/B3/B4). Skipped; margin loss solved the flip a better way.
- [ ] Phase 6 LR / duration / LoRA-capacity sweeps.
- [ ] Phase 11 scale — running (100 pairs).
