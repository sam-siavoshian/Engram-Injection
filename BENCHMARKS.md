# EI Benchmark Suite v1 (frozen before W1)

Companion to PROPOSAL.md. This file is the measurement contract: what we run, how it is scored, and what counts as evidence. Code comes later; nothing here depends on implementation details.

**One rule governs everything: no timestamp text in any query at eval time.** Time enters the model only through chi(tau_now). A benchmark that leaks dates into the prompt tests reading, not temporal understanding. Standard memory benchmarks put timestamps in text, which is exactly why the core suite must be ours.

## Part A: Standard vs build

| What we measure | Standard option? | Decision |
|---|---|---|
| Fact recall from weight memory | Nothing exists for personal facts injected into weights | **Build: PersonaFacts-100** |
| Temporal understanding of memories | Nothing exists. All standard sets put time in text | **Build: ChronoRecall-125** (the headline) |
| Capacity / interference | Nothing standard | **Build: PersonaFacts-1K** |
| Multi-session memory, external credibility | **LongMemEval** (timestamped, standard) | Adopt, adapted write protocol |
| Comparability with memory systems | **LoCoMo** (Mem0/Zep/A-MEM all report it) | Adopt, cite published numbers |
| Temporal reasoning capability (no memory) | **Test of Time** (synthetic, contamination-free) | Adopt as control only |
| General-ability retention | **MMLU, IFEval** | Adopt, fixed subsets |
| Speed | No standard fits adapter-vs-prompt | Build harness, standard metrics (TTFT, tok/s) |
| Memory footprint | No standard | Build harness, trivial |

Rejected on purpose: TimeQA (contaminated world facts, not personal memory), TempReason L2/L3 (world knowledge), MSC/DMR (saturated, Zep reports 94.8%), LaMP (temporal signal too thin), TRAM (ChronoState already covered the capability side).

## Part B: PersonaFacts-100 (recall substrate)

100 timestamped facts about one synthetic persona across a simulated 180-day window. Timestamps spread non-uniformly: clusters and gaps, like real chat. (Internal codename SaamFacts; paper uses PersonaFacts so no real name ships.)

- Identity 20 (name, job, city). Preferences 30, including 10 update pairs ("likes blue" at t1, "likes red now" at t2). Relations 25, including contradiction pairs ("John is my brother", "I hate John"). Events 25, date-central ("dentist May 3").
- Each fact: `{id, text, category, t_i, entities, conflicts_with}`. Gold answers generated programmatically from this DB. Zero annotation debt.
- **Recall QA (100 q):** direct questions, one per fact. Score: normalized exact match on the answer span, judge fallback for paraphrase. Metric: recall@100.
- **Linking QA (50 q):** the note's personalization metric. Questions requiring 2+ facts connected. Judge scores 1-5 on a pinned rubric: 1 = recited one fact, 3 = surfaced both facts without connecting them, 5 = correct implication drawn ("Saam probably avoids family dinners" from brother + hate). Judge protocol in Part F.

## Part C: ChronoRecall-125 (the temporal understanding measurement)

This is the paper's heart, so it gets the most machinery. Five families, 25 questions each. Every query is timestamp-free text; the harness sets chi(tau_now). Every gold answer computed from the fact DB.

| Family | Question shape | Gold | Scoring |
|---|---|---|---|
| **T-ABS** absolute anchoring | "When did I mention the dentist?" | date/interval from t_i | Graded: correct day = 1, off by one day = 0.5, else 0. Graded because chi resolution is coarse at long horizons by design |
| **T-REL** relative age | "What did I tell you about three days ago?" with tau_now varied | facts inside the band [2.5d, 3.5d] | F1 over the band |
| **T-ORD** ordering | "Did I get the job before or after moving to SF?" | sign of t_a minus t_b | Accuracy. 25 pairs stratified by gap size, minutes to months |
| **T-CONF** recency conflict | "What's my favorite color?" AND "What was it before?" | newest fact / superseded fact | Both correct = 1, current-only = 0.5 |
| **T-AGE** age-band + staleness | "What did we discuss last week?" and "Is my address info fresh or stale?" | band membership / age threshold | F1 for lists, accuracy for staleness |

### The four mechanisms that make it a real measurement

Accuracy alone proves recall. These four separate "understands time" from "pattern-matched the training set". All four are frozen now, before any training run.

1. **Held-out offset band.** Training tau_q offsets exclude the band [5 days, 9 days]. 40 of the 125 questions are evaluated with tau_now inside the excluded band. Report in-band vs out-of-band separately. Equal scores = learned time arithmetic. Out-of-band collapse = memorized the grid. This is the temporal analog of a train/test split.

2. **Clock-shift coherence** (extends ChronoState's shuffled-time control). Re-run the suite with chi(tau_now) shifted forward 3 days. A model that reads the clock must shift its answers coherently: a fact answered as "3 days old" must now be answered as "6 days old", a T-REL query for "3 days ago" must now return the fact that WAS 6 days old at the true now. Metric: shift-consistency %, the fraction of answers that moved exactly as the shift predicts. Random or unchanged answers under shift = the model uses surface cues, not the channel. This is the single strongest causal test we have, and no text-timestamp system can even take it.

3. **The A1 delta.** Every family scored for E1 vs A1 (identical training, chi channel zeroed). Headline preregistered number: mean ChronoRecall delta >= 15 points (H2). If A1 matches E1, the channel did nothing and the paper premise fails. Reported either way.

4. **The gap-size curve** (T-ORD). Plot ordering accuracy against the time gap between the two facts. Prediction: accuracy degrades smoothly as the gap shrinks below the encoder's finest relevant timescale, and saturates for gaps of days-weeks. A smooth psychophysics-style curve is evidence of vector-time representation. A text-timestamp baseline (A2) should be flat in gap size. Two different curve shapes = two different mechanisms, visible in one figure.

Interp add-on (reported, not scored): chi-dim knockouts. Zero the day-scale dims (T_k = 86400): T-REL day-band questions should break while week-band questions survive. Localizes WHERE in the encoding the behavior lives.

## Part D: PersonaFacts-1K (capacity and interference)

20 persona templates x 50 facts, LLM-paraphrased, validated (no duplicate entities across facts, single-span gold, answerable). Metrics:

- recall@N for N in {10, 100, 1000}
- Interference: recall of the first 100 after writing the remaining 900
- Write cost: seconds per fact, total writes/sec on GB10
- Storage: bytes per fact (adapter delta for E1, unit size for E2) vs KV bytes and raw text bytes for the same facts

## Part E: External standard anchors

- **LongMemEval-S** (arXiv 2410.10813). Primary external. We run three official subsets: temporal reasoning (133 q), knowledge update (78 q), single-session-user. Adaptation protocol: each session becomes one engram write keyed by chi(session_time); questions asked with chi(tau_now) set to the benchmark's query date. Where the official question text embeds timestamps as metadata, we report both stripped and unstripped variants and document the stripping rule verbatim in the appendix. Baselines on the same subsets: full-context (Qwen2.5-7B-Instruct-1M for the M split), RAG. Scoring: their official judge protocol, unmodified.
- **LoCoMo** (arXiv 2402.17753) public split, temporal-reasoning category + overall QA F1. Published Mem0 / Zep / A-MEM numbers cited in the comparison table. Rerun only with W3 slack.
- **Test of Time**, ToT-Semantic 500-question sample. Control, run pre and post injection on every arm. Expected flat. Catches "the adapter damaged general temporal reasoning", which recall metrics would miss.

## Part F: Scoring stack

- Closed answers: normalized exact match (lowercase, strip punctuation, normalize numbers and weekday names).
- List answers: band F1.
- Judge: **Qwen2.5-14B-Instruct, local on Spark** (already cached), temperature 0, pinned prompt, pinned rubric. Reproducible, no API dependency, no vendor drift mid-paper. 20% human spot-check on linking QA; report judge-human agreement, target Cohen's kappa >= 0.6. If kappa < 0.6 the rubric gets fixed and ALL judge scores rerun, never partially.
- Statistics: 3 seeds x every arm, mean and std everywhere, paired bootstrap for the E1 vs A1 headline delta, significance at p < 0.05.

## Part G: Speed and footprint protocols

Speed (built harness, standard metrics). Shared-box discipline: GPU-idle check before every timing run, 3 warmup turns, then median of 21 runs.

- Conditions: P0 (450-token fact prompt re-read per turn), P1 (RAG, retrieval + ~150 token context), E1 (zero memory tokens), E2.
- Per condition: time-to-first-token, decode tokens/sec, end-to-end seconds per turn on a fixed 20-turn conversation script, prefill token count, and cold adapter-swap time (the per-user flash-drive story).
- Key figure: cost vs N facts for N in {10, 100, 1000}. Prompt cost grows linearly, EI stays flat. The crossover point is the money plot.
- Power draw via nvidia-smi if the GB10 reports it sanely, else dropped with a note.

Footprint: torch max_memory_allocated + process RSS + 1 Hz nvidia-smi sampling. Report peak and steady state for inference per condition, plus the write-phase peak separately.

## Part H: Retention gate

- MMLU: fixed 500-question stratified subset, 5-shot, sampled once with a pinned seed, question list committed to the repo before W1.
- IFEval: fixed 200-prompt subset, same pinning.
- Run pre and post injection for every arm. Gate: drift <= 1 point (H4). A memory system that lobotomizes the model fails regardless of recall.

## Run matrix

| Suite | P0 | P1 | A1 | A2 | E1 | E2 | E2-sem |
|---|---|---|---|---|---|---|---|
| PersonaFacts-100 recall + linking | x | x | x | x | x | x | x |
| ChronoRecall-125 + 4 mechanisms | x | x | x | x | x | x | x |
| PersonaFacts-1K capacity | | x | | | x | x | |
| LongMemEval subsets | x | x | | | x | x | |
| LoCoMo | | x | | | x | | |
| Test of Time control | x | | x | | x | x | |
| Speed + footprint | x | x | | | x | x | |
| MMLU + IFEval gate | x | | x | x | x | x | x |

Everything above is frozen. Changes after the first training run require a logged amendment with a reason, same preregistration discipline as papers 1 and 2.
