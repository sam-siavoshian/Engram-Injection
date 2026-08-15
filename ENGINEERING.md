# EI Engineering Spec v1

Companion to PROPOSAL / BENCHMARKS / MATH / EVAL. This is the build: repo layout, config system, training and eval code, checkpoint format, reliability on a shared box, observability, tests, and the full ablation registry. Production bar, because Spark is shared with Omar and a run that dies at hour 2 must resume, not restart.

Conventions inherit from the series (Time-Model): dataclass configs, `data_gen/ model/ eval/ reports/ runs/`, preregistration, 3 seeds, deterministic generators.

---

## 1. Repository layout

```
engram-injection/
  pyproject.toml            # uv, torch 2.11 cu130, transformers, pytest; pinned
  README.md  PROPOSAL.md  BENCHMARKS.md  MATH.md  EVAL_AND_THESIS.md  ENGINEERING.md
  PREREGISTRATION.md        # frozen hypotheses + arm/control registry hash

  engram/
    __init__.py
    config.py               # EngramConfig, ArmConfig, ABLATIONS registry (Section 8)
    chrono.py               # chi(tau): re-export of series encoder, frozen (single source of truth)
    model_e1.py             # QwenTime wrapper (series module) + E1 adapter surface
    model_e2.py             # EngramBank: per-fact units, learned-metric gate, exact delete
    data/
      facts.py              # PersonaFacts-100 / -1K generators (seeded, validated)
      episodes.py           # tau_q sampler + recall/temporal/linking episode renderers
      chrono_recall.py      # ChronoRecall-125 builder + gold computed from fact DB
      manifest.py           # content-hash every dataset; refuse silent drift
    train/
      trainer_e1.py         # monolithic LoRA trainer
      trainer_e2.py         # per-unit write + joint gate calibration
      checkpoint.py         # atomic save/load, weights_only-safe (Section 4)
      loop.py               # step loop, resume, signal handling, heartbeat (Section 5)
      metrics.py            # per-step JSONL emit: loss, lr, grad_norm, alpha_norms, mem
    eval/
      harness.py            # run any suite against a checkpoint -> reports/
      scorers.py            # exact-match, band-F1, shift-consistency, gap-curve
      judge.py              # Qwen2.5-14B local judge, pinned rubric, kappa check
      probes_security.py    # injection + poisoning + extraction + deletion (EVAL Section 4)
      probes_deploy.py      # live-conversation harness, false-memory, cold-start
      capability.py         # HumanEval/MBPP + MMLU/IFEval retention gate
    interp/
      gate_ablation.py      # alpha zeroing, chi-dim knockouts, delta-tau probe
  scripts/
    run_arm.sh              # one arm, one seed; caffeinate+nohup+heartbeat+sentinel
    run_grid.sh             # full arm x seed matrix with the overlap lock
    make_data.sh
  tests/                    # pytest; unit + integration + property + regression (Section 7)
  runs/<arm>/<seed>/        # checkpoints, metrics.jsonl, heartbeat, sentinel, config snapshot
  reports/current/          # generated tables + figures, the canonical bundle
```

Design rule: `chrono.py` is the ONLY definition of chi. E1 and E2 both import it, so the encoding cannot silently fork between arms. Same discipline the series used for its v15 config version constant.

---

## 2. Config system

Frozen dataclasses, one snapshot written into every run dir, hash in PREREGISTRATION. No magic numbers loose in code.

```python
@dataclass(frozen=True)
class EngramConfig:
    base_model: str = "Qwen/Qwen2.5-3B-Instruct"
    timescales: tuple = V15_TIMESCALES          # 15 scales -> chi is 31-dim
    inject: str = "film"                          # film | additive (A: ablation)
    lora_rank: int = 8
    lora_targets: tuple = ("q_proj","k_proj","v_proj","o_proj")
    lora_lm_head: bool = True
    chi_channel: bool = True                      # False = A1 control
    lr: float = 1e-3
    grad_clip: float = 1.0
    max_steps: int = 4000
    ckpt_every: int = 200
    eval_every: int = 500
    keep_last: int = 3                            # + best-by-val
    seed: int = 0
    offset_holdout: tuple = (5*86400, 9*86400)    # BENCHMARKS mechanism 1
    e2_layers: tuple = tuple(range(12, 25))       # mid-band value units
    e2_topk: int = 8
    e2_decay_lambda: float | None = None          # None = no decay prior
```

An **arm** is a named diff over this base (Section 8 registry). `ArmConfig(id, parent, overrides, isolates)`. The grid runner enumerates arms x seeds from the registry so the run matrix is code, not a wiki table.

---

## 3. Training code

### 3.1 E1 (monolithic LoRA)

Objective (MATH Section 4): answer-token cross-entropy over episodes, chi driven per sample.

```
for step in range(cfg.max_steps):
    fact = sample_fact(rng)
    tau_q = sample_offset(fact.t_i, rng, holdout=cfg.offset_holdout)   # excludes val band
    x, y = render_episode(fact, tau_q, rng)                            # recall/temporal/linking
    chi  = chrono(tau_q) if cfg.chi_channel else zeros(31)             # A1 flips this
    loss = ce_on_answer_tokens(model(x, chi), y)
    loss.backward(); clip_(cfg.grad_clip); opt.step(); opt.zero_grad()
    log_metrics(step, loss, grad_norm, alpha_norms(model), gpu_mem())
    if step % cfg.eval_every == 0: run_val(model, held_out_offset_band)
    if step % cfg.ckpt_every == 0: checkpoint.save(run_dir, model, opt, step, rng)
```

Trainable surface: LoRA A/B + chrono projectors (W_gamma, W_beta, b) + per-layer alpha gates. ~9.58M params (measured). Base frozen, never in the optimizer.

### 3.2 E2 (engram bank)

Two-phase write (MATH Section 4). Phase 1: fit unit i (u_i^l, v_i^l on layers 12-24) with its gate forced open, everything else frozen. Phase 2: joint gate calibration over all units with the sparsity prior, learning the gate weights and the **diagonal metric M** (MATH Prop 3, the fix for the 66-second-peak kernel). Key buffer k_i = chi(t_i) is frozen, never trained.

**Write idempotency** (EVAL Section 1.3 + Sam's prod bar): writing the same fact twice must not double its effect. Enforced by keying units on a content hash; a re-write updates unit i in place rather than appending a duplicate. Tested (Section 7).

### 3.3 Determinism

Every RNG seeded (python, numpy, torch, cuda). `cudnn.deterministic=True, benchmark=False`. Data order is a seeded stream, reproducible from (seed, step). This is what makes resume equal to no-crash (Section 5, verified R2).

---

## 4. Checkpoints and model weights

**What we save:** only the trainable adapter, never the 3B base. E1: LoRA A/B, chrono projectors, alpha gates. E2: per-unit (u_i, v_i, k_i), gate MLP weights, metric M. Plus optimizer state, step, and all RNG states, so resume is exact.

**Adapter size:** ~19 MB for E1 (measured, 9.58M params bf16). This IS the per-user flash drive. The base is shared and loaded once per process.

**Atomic write:** serialize to `ckpt.pt.tmp`, `os.replace()` to `ckpt.pt`. POSIX rename is atomic, so a crash mid-write never leaves a half-file that a resume would load. Verified: the test asserts no `.tmp` survives.

**Rotation:** keep last `keep_last=3` + the best-by-val-loss checkpoint, symlinked `best.pt`. Bounded disk on the shared box.

**Security-safe load** (the torch.load caveat): production checkpoints avoid arbitrary pickles. RNG states are stored as tensors, optimizer state via its own `state_dict`, so `weights_only=True` loads cleanly. Checkpoints are written and read only by our own runs under `runs/`; we never load a checkpoint from an untrusted source. The doc states this so a reviewer of the code knows it is deliberate, not overlooked.

**Provenance:** each checkpoint header carries {config hash, git commit, dataset manifest hash, step, wall-clock}. A result is traceable to exact code + data.

---

## 5. Reliability on a shared box

Spark is Omar's. The run must survive SSH drops, sleep, preemption, and a 2-hour gap, and must never stomp Omar's jobs. This is the section Sam's prod bar cares about most, so it is grounded by a real test (Section 9, R1/R2 PASS).

### 5.1 Crash and resume

- **Resume = load latest checkpoint** (params + optimizer + RNG + step) and continue. Verified R2: an interrupted run reproduces the uninterrupted run's per-step loss and final weights within GPU tolerance. So "server came back 2 hours later" costs at most `ckpt_every` steps of recompute, nothing else.
- **Round-trip exactness** (R1): save -> destroy -> load yields bitwise-identical trainable weights. No silent drift on reload.

### 5.2 Overlap and preemption (shared-box discipline)

- **Single-writer lock:** `runs/<arm>/<seed>/.lock` (PID + host). A second launch of the same arm/seed refuses rather than corrupting the run dir. Handles the "cron fired twice / overlapping runs" case from Sam's prod bar.
- **Preempt-friendly:** SIGTERM/SIGINT handler checkpoints then exits 0. If Omar's job needs the GPU, `kill -TERM` leaves a clean resumable state, never a corrupt one.
- **Pre-launch guard** (CLAUDE.md shared-box rule, encoded in `run_arm.sh`): refuse to start if GPU util > 50% or free GPU mem < 30 GB or free RAM < 20 GB. The script checks `nvidia-smi` + `free -h` and aborts with a message instead of launching into contention.
- **Memory cap:** `torch.cuda.set_per_process_memory_fraction(headroom/total)` so we cannot balloon into Omar's allocations.

### 5.3 Liveness

- **Heartbeat:** touch `runs/.../heartbeat` every 60 s. An orchestrator (or Sam) detects a stalled process as a stale heartbeat, distinct from a slow one.
- **Sentinels:** `.done` on clean finish, `.failed` (with traceback tail) on exception. The grid runner reads sentinels to know what to retry, and retry is safe because resume is idempotent.
- **Launch pattern:** `caffeinate -dimsu nohup ... & disown` under `tmux new-session -s saam-<arm>` so it survives disconnect, sleep, and is visible to Omar as mine.

---

## 6. Observability

Debuggable at 3am without shelling in, per the prod bar. No external service (offline box), everything local and greppable.

- **`metrics.jsonl`**, one line per step: `{step, loss, val_loss, lr, grad_norm, alpha_norm_mean, alpha_norm_by_layer, gpu_mem_gb, tokens_seen, wall_s}`. Append-only, survives crash, resumable.
- **Live plots:** `reports/current/` regenerated on each eval tick: loss curves (train vs held-out band), alpha-gate heatmap (layer x step), emergence overlay (recall vs ChronoRecall vs step), gradient-overlap trend. The paper figures ARE the monitoring dashboard, built once.
- **Run manifest:** `run.json` with config, git commit, data hashes, host, GPU, start/end, final metrics. One file tells the whole story of a run.
- **Health = real health:** a run is "healthy" iff heartbeat is fresh AND loss is finite AND grad_norm is bounded, not merely "process alive". A NaN loss trips `.failed` immediately rather than burning hours.
- **Alerting:** on `.failed`, optional push via Sam's configured channel with the traceback tail and run id. Silent failure on a shared box is the worst outcome.

---

## 7. Tests

pytest, test-driven where it counts. Fast tier runs on CPU/laptop; GPU tier runs on Spark. 100% of the load-bearing code paths, per Sam's bar.

**Unit (CPU, fast):**
- `chi` shapes = 31, determinism, and the Prop-1 bilinearity identity as an assert (max err < 1e-8, already green in math_checks N1).
- Config validation: bad arm override raises; frozen config is immutable.
- Data generators deterministic under seed: same seed -> identical fact DB hash; gold answers computable for every question; no duplicate entities in PersonaFacts-1K validator.
- Offset sampler never emits into the held-out band.
- Scorers: exact-match normalization, band-F1 edge cases, shift-consistency on a synthetic equivariant vs non-equivariant model.

**Integration (GPU, Spark):**
- Smoke: 2-fact end-to-end train, loss -> 0, fact recalled (already PASS).
- Checkpoint round-trip R1 + resume-determinism R2 (already PASS, Section 9).
- Eval harness on a fixture checkpoint produces a complete report with no NaN.
- E2 write idempotency: write fact twice -> one unit, unchanged recall.
- E2 exact deletion: delete unit -> target recall < 10%, neighbor >= 95% (M8), and no probe recovers it.

**Property:**
- Clock-shift equivariance holds for a hand-built oracle model and fails for a shuffled one (validates the metric itself before we trust it on the real model).

**Regression:**
- Golden metrics: a fixed (seed, 200-step) micro-run's loss trajectory pinned; CI fails if a refactor moves it beyond tolerance. Catches silent training-path breakage.

Anti-gaming: no test asserts a hardcoded "pass". Every green links to a produced artifact (a report file, a recovered weight hash), per the last-line-of-defence norm.

---

## 8. Ablation registry

The scientific core. Every arm is one config diff isolating one variable. Grouped by what they defend. The grid runner reads this table as code.

### 8.1 Baselines (is weight memory even the right idea)

| id | diff | isolates |
|---|---|---|
| P0 | facts as JSON in system prompt | is EI competitive at all |
| P1 | RAG, embed top-k + timestamp in chunk text | the industry default |
| P2 | full-context (Qwen2.5-7B-1M) on LongMemEval-M | long-context vs parametric |

### 8.2 The channel (does time-in-weights do anything) — MATH-driven

| id | diff | isolates | prediction |
|---|---|---|---|
| A1 | chi channel zeroed, else identical | THE ablation: the time channel's contribution | ChronoRecall collapses, recall survives (H2 >= 15 pt) |
| A2 | timestamps as text, channel off | "just put the date in the prompt" | ties on ABS, loses shift-coherence + ORD gap-curve |
| A-add | additive injection instead of FiLM | Corollary 1: is the product term necessary | additive < FiLM under matched budget (toy: 0.93 vs 0.40) |
| A-lin | linear (non-FiLM) chi readout head | can a linear map alone compute age | fails without the bilinear interaction (N5) |

### 8.3 Encoding ablations (which parts of chi matter) — Prop 2

| id | diff | isolates |
|---|---|---|
| A-nolog | drop the log1p dim | coarse (ordering) vs fine (phase) split; predict ORD degrades |
| A-fast | keep only T <= 1024 s scales | do short scales alone suffice for day-week memory (should fail) |
| A-slow | keep only T >= 86400 s scales | do day/week scales carry the load |
| A-day-knock | zero the T=86400 dims at eval | localization: day-band queries break, week-band survive (interp) |

### 8.4 Capacity / PEFT ablations — Section 5

| id | diff | isolates |
|---|---|---|
| A-rank | LoRA rank in {2, 4, 8, 16, 32} | slots-vs-recall curve; where interference starts |
| A-ia3 | IA3 instead of LoRA (series sibling) | PEFT-shape dependence |
| A-mlp | LoRA on MLP up/down too | does attention-only saturate at N=1000 |
| A-layers | inject top-half vs bottom-half vs all | where in depth temporal binding lives |

### 8.5 E2 architecture ablations — Prop 3, Prop 4

| id | diff | isolates |
|---|---|---|
| E2-sem | key k_i = content embedding, not chi(t_i) | reproduces MEGa; the key-type head-to-head |
| E2-raw | gate metric M forced to identity | Prop 3: predict sidelobe confusions at 1.8 h / 7 h / 14 h |
| E2-decay | decay prior on vs off | the note's forgetting lever, measured |
| E2-topk | top-k gate in {1, 4, 8, all} | sparsity vs recall vs interference |

### 8.6 Control battery (falsification) — EVAL Section 1.2

C1-C6 from EVAL_AND_THESIS: no-clock, shuffled-time, constant-time, scrambled-fact, write-order-swap, text-time. Each kills one skeptical reading; C2 and C3 are the reviewer's first reach and run unprompted.

Every ablation runs 3 seeds. Cost-managed: the full arm set at 3B is the W1-W3 grid (~3-4 GPU-days); the rank/timescale sweeps run at 0.5B/1.5B first (cached) to shape the space cheaply, then confirm the chosen points at 3B.

---

## 9. Grounded reliability result

`scripts/resume_test.py`, Spark GB10, 2026-08-15. E1 stack, 4-fact fixture, checkpoint at step 6 of 12, model + optimizer destroyed (`del` + `empty_cache`), rebuilt from scratch, reloaded, resumed to step 12. Compared against an uninterrupted 12-step run with the same seed.

- **R1 checkpoint round-trip: EXACT.** Save -> destroy -> load into a fresh model yields bitwise-identical trainable weights (pre-hash = post-hash = `599eb72b891452a7`).
- **R2 resume determinism: bitwise, not just within tolerance.** Max per-step loss gap **0.00e+00**, final-weight norm gap **0.00e+00**, and the resumed run's final-weight SHA equals the continuous run's (`1ebea45536f1af2c`). The crash left no trace in the result.
- **Atomicity:** no `.tmp` checkpoint survives the write (asserted).
- Training checkpoint (adapter + AdamW moments + RNG) = 110 MiB / 465 tensors; the inference-only adapter is ~19 MB. Peak 12.0 GiB, trivial in the 121 GB unified pool.

This is the proof behind Section 5: a run that dies at step 6 and resumes is indistinguishable, to the bit, from one that never crashed. "Server came back 2 hours later" is a solved problem, not a hope.

---

## 10. What ships in the repo

Reproducibility bundle, series norm: pinned `pyproject.toml` + `uv.lock`, seed list, dataset manifests (hashes, not the raw 3B), all adapter checkpoints (small), `reports/current/`, `PREREGISTRATION.md` with the frozen registry hash, and a `REPRODUCIBILITY.md` with the exact Spark commands. The base model is referenced by HF id, never vendored.
