# Engram Injection: Time-Keyed Parametric Memory in a Frozen Language Model

Paper 3 of the time-injection series. Working spec v1, 2026-08-15.
Measurement contract: BENCHMARKS.md. Math backbone: MATH.md.

Series so far:

1. **Chronometric Injection** (SPIE DCS 2027 manuscript). 31-dim elapsed-time channel into a frozen Qwen residual stream. Repo: [github.com/sam-siavoshian/Time-Model](https://github.com/sam-siavoshian/Time-Model).
2. **ChronoState** (arXiv:2608.09124, submitted Aug 10 2026). Hidden elapsed time composed with symbolic task state. 0.9305 accuracy, honest negative: prompt+LoRA still beats the hidden channel on some tasks.
3. **This paper.** Store the past, not just the present.

## 1. Thesis

The June 4 note set the chain:

    temporal understanding  <-  memory  <-  context window

Papers 1 and 2 inject "now". Paper 3 injects "then": facts extracted from conversation get written into adapter weights, each bound to chi(t_i), the same 31-dim chronometric basis the series already uses for current time. At query time the existing channel carries chi(tau_now). The gap between write time and query time becomes something the forward pass can compute with, not something the prompt has to spell out. Memory before computation.

One temporal representation serves both directions. That is the elegance claim of the series.

## 2. Inherited from the series (fixed, not re-derived)

- Base model: `Qwen/Qwen2.5-3B-Instruct`, frozen, BF16.
- Encoding: chi(tau) = [sin(tau/T_k), cos(tau/T_k)] for 15 timescales + log1p(tau) = 31 dims. T_k in {2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096, 16384, 65536, 86400, 604800} seconds. No 2*pi factor (v15 convention).
- Injection: AdaLN-Zero FiLM per decoder layer except the final one. h' = h + alpha * (gamma(chi) * h + beta(chi)), alpha zero-init, gamma bias-init 1.
- PEFT: LoRA rank 8 on q/k/v/o all layers + lm_head. IA3 as the PEFT-sibling ablation.
- Protocol: 3 seeds (0, 1, 2), preregistration before runs, falsification section in the paper.
- Code: `model/qwen_time.py` v15 from Time-Model, copied into the new workspace.

## 3. Novelty (verified 2026-08-15)

Two parallel literature sweeps, ~60 sources checked. **No prior work both (a) writes per-fact memories into model weights and (b) keys them with a continuous time encoding.** The combination is open as of Aug 2026. Each half exists separately, so the window is narrowing. Ship this year.

Must-cite nearest neighbors and what each lacks:

| Work | What it does | What it lacks |
|---|---|---|
| MEGa (2504.21239) | Each event memory = dedicated gated LoRA | Gate keys purely semantic. No time at all. Closest structural overlap |
| User as Engram (2606.19172) | Per-user facts as edits to a hash-keyed Engram table + shared adapter | Atemporal. Hash triggers, not timestamps |
| SPIKE (AAAI 2026) | Sparse weight edits anchored to temporal markers | Markers are discrete date strings, not continuous vectors. World facts, not episodic memory |
| MaT-LoRA (2602.11965) | LoRA evolving on a learned temporal manifold | Corpus drift prediction. No per-fact memory, no elapsed-time input at inference |
| Cycle Encoding (2503.04150) | Continuous calendar-time encoding post-trained into the model | Aligns existing knowledge. Injects nothing, base not frozen |
| TC-LoRA (Oct 2025) | Hypernet emits LoRA conditioned on continuous timestep, frozen backbone | "Time" = diffusion denoising schedule, vision domain |
| PLUM (2411.13405) | LoRA remembers user conversations, order-aware loss | Conversation order only, no wall clock |
| Cartridges (2506.06266) | Corpus distilled into a trained KV cache via self-study | Timeless. But owns the efficiency numbers: 38.6x memory, 26.4x throughput vs ICL. That is our cost bar |
| Time vectors (2312.13401) | Time periods live in weight-diff directions | Corpus-level, discrete periods, no runtime channel |
| Titans (2501.00663) | Test-time weight memory, surprise-gated | Recency only via decay. No explicit timestamp |
| Zep/Graphiti (2501.13956) | Bi-temporal knowledge graph memory | Non-parametric. The thing EI replaces, and the natural external baseline |
| TokenMem (2607.22625) | Frozen LLM + zero-init gated adapter reads a memory bank | Memory stays outside the weights, untimed |

Naming risk: "Engram" is crowded now. DeepSeek Engram (2601.07372, Jan 2026) owns the word for hashed n-gram lookup memory, and "User as Engram" (Jun 2026) builds on it. Two options: keep **Engram Injection** with an explicit positioning paragraph against the DeepSeek lineage, or brand as **ChronoEngram** and keep the series' Chrono- prefix ("Chronometric" has zero collisions). Recommendation: ChronoEngram as title brand, EI stays the method acronym. Sam decides at writing time.

Also flagged: paper 1 is not findable on arXiv or Google as of Aug 15, and ChronoState's bibliography does not cite it. If paper 1 should anchor the series publicly, upload the SPIE manuscript to arXiv.

## 4. Method

### 4.1 E1: time-baked memory adapter (headline arm, minimal)

One memory adapter, the v15 LoRA stack, trained jointly on recall episodes for all facts.

A fact is (text f_i, timestamp t_i). A training sample: draw a simulated query time tau_q > t_i from a log-spaced offset grid (1 minute to 90 days after t_i), render a recall episode phrased relative to tau_q (plain recall QA, temporal QA, linking QA), drive the channel with chi(tau_q), loss on answer tokens only.

t_i never appears as an input vector. It enters through supervision: every sample pairs chi(tau_q) with language grounded at age delta_i = tau_q - t_i. Binding by correlation. The inference interface stays identical to papers 1 and 2: a single chi(tau_now).

Claim tested: the chronometric channel plus a curriculum is enough to store time-addressed facts in frozen-model adapters.

Temporal generalization control: hold out a band of tau_q offsets from training. Eval on held-out offsets separates "learned time arithmetic" from "memorized the grid".

Resolves the June note's open question (TAU as own channel vs per-fact metadata): own channel, metadata-free. The A2 ablation (below) tests the metadata alternative head-to-head.

### 4.2 E2: engram bank (architecture arm)

Per-fact unit i:

- Frozen key buffer k_i = chi(t_i). The timestamp is stored, inspectable, not learned.
- Rank-1 value pair (u_i, v_i) per mid-band layer (layers 12..24).
- Shared gate MLP: g_i = sigmoid(w . [h_mean, chi(tau_now), k_i, chi(tau_now) * k_i]), top-k sparsified.
- Layer contribution: h += sum_i g_i * v_i (u_i . h).

Write = fit unit i on its episodes with its gate forced open, everything else frozen, then one joint gate-calibration pass. What this buys over E1: exact deletion (drop the unit), analytic decay (gate prior on delta-tau, mirroring the note's forgetting levers), per-memory inspectability, and honest capacity accounting.

Key-type ablation: swap k_i = chi(t_i) for k_i = content embedding. That reproduces MEGa and gives a direct head-to-head against the closest prior work inside our own codebase.

### 4.3 Extraction layer

Rule-based, keyword + sentiment, exactly per the June note. "Hello, how are you" is not memory. "Saam hates John" is. All benchmark results run on ground-truth fact lists so extraction quality stays orthogonal to the memory claim. The extractor gets its own precision/recall eval on 200 labeled utterances, reported separately.

## 5. Data

**SaamFacts-100**: 100 timestamped facts about one user across a simulated 180-day window.

- Identity: 20 (name, job, city).
- Preferences: 30, including 10 conflict-update pairs ("I like blue" at t1, "actually I like red now" at t2).
- Relations: 25, including contradiction pairs ("John is my brother", "I hate John").
- Events: 25, timestamp-central ("dentist appointment May 3").

Probe sets:

- Recall QA: 100 questions.
- Linking QA: 50, LLM-judge scored 1-5, fixed rubric, 20% human spot-check. Note's personalization metric.
- Temporal suite: 125 = 5 categories x 25. (a) absolute date, (b) relative ("two days ago"), (c) ordering ("which came first"), (d) recency conflict, both "what is it now" and "what was it before", (e) age-band ("what did you learn last week vs today").

**PersonaFacts-1000** for the capacity curve: templated + paraphrased + validated.

3 seeds everywhere. Generators live in `data_gen/` per series convention.

## 6. Baselines and ablations

| Arm | What | Kills which alternative |
|---|---|---|
| P0 | Facts as JSON in system prompt (note's vanilla) | Is weight memory even competitive |
| P1 | RAG: embedding top-k with timestamp metadata in chunks | The industry default |
| A1 | EI with the chi channel zeroed | THE ablation. Isolates the time channel's contribution |
| A2 | Timestamps as text inside training strings, channel off | Metadata alternative from the note |
| A3 | IA3 instead of LoRA (optional) | PEFT-shape dependence, series convention |
| E2-sem | Engram bank with semantic keys | MEGa reproduction, key-type ablation |

External systems (Mem0, Zep, A-MEM): cite their published LoCoMo numbers in the context table. Rerun only if week 3 has slack.

## 7. Measurements

- M1 recall /100. Target: match P0's ~100%.
- M2 latency + throughput end to end. 450-token prompt re-read every turn vs zero-prompt adapter. Tokens/s, time-to-first-token.
- M3 personalization depth. Judge score on 50 linking questions.
- M4 peak VRAM / unified memory, both setups.
- M5 temporal suite. The new capability. E1 vs A1 delta is the headline number.
- M6 capacity + interference. N in {10, 100, 1000}. Recall of the first 100 after writing the rest. Writes per second.
- M7 retention. MMLU 500-question subset + IFEval subset, before vs after injection. Drift target <= 1 point.
- M8 deletion (E2). Drop 10 units: target recall < 10%, neighbor recall >= 95%.
- M9 cost accounting. Bytes per fact stored, write cost in seconds per fact, prefill FLOPs saved per query. Cartridges' 38.6x memory / 26.4x throughput vs ICL is the published bar to reference.

External benchmarks:

- **LongMemEval** (2410.10813): primary. Timestamped multi-session histories, 133 temporal-reasoning + 78 knowledge-update questions. Sessions written as engrams keyed by session timestamp. The M split (~1.5M tokens) is the context-window-extension test.
- **LoCoMo** (2402.17753): comparability anchor, Mem0/Zep/A-MEM all report it.
- **PersonaMem** 32k tier if time allows: preference evolution is exactly what a when-tagged memory should win.

## 8. Preregistered outcomes

- H1: E1 recall >= 95 at N=100.
- H2: E1 beats A1 on the temporal suite by >= 15 points. The channel matters or the paper's premise fails.
- H3: End-to-end speedup >= 1.3x vs P0 at N=100, 3B scale.
- H4: Retention drift <= 1 point.
- H5: E2 deletion clean per M8.

Failures get reported as failures. ChronoState printed its own negative (prompt+LoRA beat the hidden channel). Same norm here.

## 9. Interpretability (series signature)

- Alpha-gate zeroing during recall: temporal-suite collapse if and only if the channel is causal.
- Chi-dim knockouts: zero the day-scale dims, day-band queries should break while week-band queries survive.
- Linear probe for delta-tau on the residual stream during recall.
- E2 gate heatmaps: gate mass vs fact age, does recency structure emerge.

## 10. Infrastructure

- **Spark (DGX GB10, shared with Omar)**: torch 2.11.0+cu130 venv proven working. Qwen2.5 0.5B/1.5B/3B/7B/7B-1M/14B already in the HF cache, zero downloads needed. Workspace: `~/Desktop/saam-engram` (created 2026-08-15, smoke test in `logs/smoke.log`). Shared-box protocol: check `nvidia-smi` + `free -h` before every launch, tmux sessions prefixed `saam-`, stop if Omar's jobs need the headroom.
- Models: 3B primary (series continuity, direct comparability), 7B scale check. Qwen2.5-7B-Instruct-1M is cached and available as a long-context baseline for LongMemEval-M.
- Estimated compute: full grid 3-4 GPU-days on the GB10. Everything fits in unified memory with margin at 3B.
- Laptop mirror: `~/Engram-Injection`.

## 11. Timeline

- W1 (Aug 17-23): data generators, E1, P0/P1/A1/A2 at 3B.
- W2: temporal suite, capacity curve, 7B scale check.
- W3: E2 bank, deletion, interp probes, LongMemEval subsets.
- W4: writing. Target: SPIE DCS 2027 companion to ChronoState + arXiv preprint.

## 12. Risks

- Interference at N=1000. Mitigation: E2 exists for exactly this, plus an MLP-target LoRA arm if attention-only saturates.
- Offset memorization masquerading as time arithmetic. Mitigation: held-out tau_q band.
- LLM-judge validity. Fixed rubric, human spot-check.
- "This is just fine-tuning" reviewer. Answer: A1 delta, exact deletion, cost table, causal gate evidence. Fine-tuning does none of those.
- Naming collision with DeepSeek Engram. Section 3.
- Paper 1 not publicly citable. Consider arXiv upload of the SPIE manuscript.

## 13. Decisions left for Sam

1. Title: ChronoEngram vs Engram Injection. (Recommendation: ChronoEngram.)
2. Rerun Mem0/Zep on LoCoMo ourselves, or cite published numbers. (Recommendation: cite, rerun only with W3 slack.)
3. Include Qwen2.5-7B-Instruct-1M as the long-context baseline on LongMemEval-M. (Recommendation: yes, it is already cached.)

## Appendix: why the cost story works

Qwen2.5-3B: 36 layers, 2 KV heads, head_dim 128. KV cache = ~36 KB per token in BF16. 100 facts as a 450-token prompt = ~16 MB of KV re-prefilled every conversation, plus ~2.8 TFLOPs of prefill per turn. The E1 adapter is a fixed ~19 MB (9.58M trainable params, measured on Spark) once, amortized across every turn, with zero per-turn prefill for memory. Prompt cost grows linearly with fact count. Adapter cost does not. The crossover is early and the gap widens with N and with model size. E2 storage is ~100 KB per fact per mid-band config, comparable to prompt KV at rest but with no prefill compute and no attention cost over memory tokens.
