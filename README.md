# Engram Injection

Time-keyed parametric memory in a frozen language model. Paper 3 of the time-injection series.

Working title candidate: **ChronoEngram**.

## The idea

Today a model "remembers" you by re-reading facts pasted into the prompt every turn (system prompt or RAG). Memory lives outside the weights, and the model has no sense of *when* anything happened.

Engram Injection writes facts into the model's weights instead, and keys each fact to the moment it happened using the same 31-dimensional chronometric encoding the series already uses for *now*. At query time the existing channel carries the current time; the gap between write time and query time becomes something the forward pass computes with, not something the prompt spells out.

    temporal understanding  <-  memory  <-  context window

Papers 1 and 2 inject *now*. This one injects *then*.

## Series

1. **Chronometric Injection** — 31-dim elapsed-time channel into a frozen Qwen residual stream via per-layer AdaLN-Zero FiLM. ([Time-Model](https://github.com/sam-siavoshian/Time-Model), SPIE DCS 2027)
2. **ChronoState** — hidden elapsed time composed with symbolic task state. ([arXiv:2608.09124](https://arxiv.org/abs/2608.09124))
3. **Engram Injection** — this repo.

## Status

Specification complete and plumbing verified on hardware. Full training + eval implementation is the next phase (W1). Nothing here is a published result yet.

Grounded on Spark (NVIDIA GB10), Qwen2.5-3B-Instruct, 2026-08-15:

| Check | Result |
|---|---|
| End-to-end write + recall (smoke) | PASS: one fact written under chi(3 days), recalled after 2 steps |
| Math backbone (N1-N6) | age is bilinear in chi, verified to 8e-10; FiLM vs additive 0.93 vs 0.40 |
| Checkpoint round-trip + resume | bitwise-exact: interrupted run reproduces uninterrupted run, loss gap 0.00 |
| Vanilla security baseline | prompt-injection leak 2/5, false-memory fabrication 0/4 |

## Documents

- [`PROPOSAL.md`](PROPOSAL.md) — method (E1 time-baked adapter, E2 engram bank), data, baselines
- [`BENCHMARKS.md`](BENCHMARKS.md) — measurement contract; ChronoRecall-125 and its four temporal-understanding mechanisms
- [`MATH.md`](MATH.md) — the backbone: relative age is bilinear (Prop 1), why FiLM is the right injector, the gate kernel, exact deletion
- [`EVAL_AND_THESIS.md`](EVAL_AND_THESIS.md) — training controls, deployment UX, coding capability tax, security, and why the paper matters
- [`ENGINEERING.md`](ENGINEERING.md) — repo layout, checkpoints, shared-box reliability, observability, tests, full ablation registry

## Method in one paragraph

A fact is (text, timestamp). **E1** trains one LoRA adapter on recall episodes where the chronometric channel is set to a simulated query time; the fact's timestamp never enters as input, it binds by correlation to language grounded at the fact's age. **E2** gives each fact its own rank-1 weight unit with a frozen `chi(timestamp)` key and a learned-metric gate, which buys exact deletion (a right-to-be-forgotten primitive with a computable bound), analytic decay, and per-memory inspectability. The base model stays frozen throughout.

## Reproducing

Base model `Qwen/Qwen2.5-3B-Instruct`, frozen. Series chronometric module (`model/qwen_time.py`, v15) provides the 31-dim encoder and FiLM injection. Scripts under `scripts/` are the grounding checks; the training/eval package lands in W1. See [`ENGINEERING.md`](ENGINEERING.md) for the run protocol.

## License

MIT.
