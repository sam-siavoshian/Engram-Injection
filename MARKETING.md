# Engram Injection. marketing copy

Repo-tied copy for the preprint push. Hold all of it until the arXiv preprint is live and the repo flips public. Numbers below are either measured (marked) or preregistered targets (marked). Do not ship a claim as a result until the run produces it.

## Hook (≤15 words)

Prompt memory gets re-read every turn, blind to time. Bake it into the weights instead.

## One-liner / repo description (≤100 chars)

Inject conversation facts into a frozen LLM's weights, each keyed to when it happened.

## Tagline / sub-hook (≤80 chars)

Weight-space memory, keyed by when. Not another RAG index.

## Value props (3, concrete)

1. Timestamped memory in the weights: the model works out how long ago something happened from a stored time it never sees as text. That age signal is provably bilinear in the encoding (verified to 8e-10).
2. A long history rides in a ~19 MB adapter instead of the KV cache. LongMemEval-M is ~1.5M tokens; the adapter is written once, not re-read every turn.
3. Provable forgetting: exact deletion with a computable bound. Drop one memory unit and the fact is gone. RAG indexes and prompt logs cannot promise that.

## Vs alternatives

Honest table. RAG and agent-memory systems win where they win: instant writes and production maturity. We are a research method with a different bet.

| | Engram Injection | RAG | Agent memory (Mem0/Zep) | MEGa |
| --- | --- | --- | --- | --- |
| Where memory lives | weights | text index | text / graph DB | weights |
| Sense of *when* | native (31-dim time key) | date string in the chunk | timestamp metadata | none |
| Provable deletion | yes, exact + bounded | no (stale index lingers) | no | partial |
| Live writes | offline / slow (honest) | instant | instant | offline |

MEGa is the closest prior work: it also injects event memories into weights. The difference is the time key. MEGa gates on semantic similarity only, so it has no notion of when an event happened. That gate is exactly our E2-sem ablation.

## The one thing that's actually new

Everyone has half of this. A whole wave of 2025-2026 work writes memories into adapters of frozen models with no time representation. A separate thread gives models continuous time encodings but writes no memories. Nobody has keyed a weight-space memory by a continuous timestamp. That intersection is the paper.

## Social blurbs (queued for preprint day, not before)

- X (≤280): most AI memory is a text index re-read every turn. we bake facts into a frozen model's weights instead, each stamped with when it happened, via the same 31-dim time channel from our last two papers. preprint + code: [link]
- Show HN title (≤80): Show HN: Engram Injection – timestamped memory baked into a frozen LLM's weights

## Show HN body (for preprint day)

What it does: writes facts from a conversation into a frozen Qwen2.5-3B's weights through a small adapter, and keys each fact to the moment it happened using a 31-dimensional time encoding. At query time the model reads the current time through the same channel, so "what did I tell you last week" is answered from weights, with no dates in the prompt.

Why it exists: this is paper 3 of a series on injecting time into language models. Papers 1 and 2 gave a frozen model a sense of *now*. This one gives it a sense of *then*, and tests whether memory-in-weights buys temporal understanding, context relief, and cheaper serving.

The non-obvious part: relative age (query time minus write time) turns out to be exactly a bilinear function of the time encoding, so a single FiLM layer can compute it. We verified that numerically before training anything (linear readout gets it wrong, the bilinear interaction gets it exactly).

Limitations, stated: writes are offline, not live, so this is consolidated memory, not real-time capture. Results are on a 3B model. The temporal-understanding gains are preregistered targets we are still running, not final numbers. Deletion is exact by construction; everything else is a bet we are measuring.

## Notes for whoever runs the push

- Repo flips public the day the preprint drops. Not before. The docs name the closest competitors and lay out the full method.
- Swap [link] for the arXiv URL in both blurbs.
- Do not post the Show HN until the numbers are real. HN reads a "targets" table as vaporware and it burns the one shot.
- Title brand is still open: ChronoEngram vs Engram Injection. The Show HN title uses Engram Injection; switch if the paper does.
