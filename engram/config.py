"""Frozen configs + the ablation registry (ENGINEERING Section 2 and 8).

An arm is a named diff over EngramConfig. The grid runner enumerates
ABLATIONS x SEEDS so the run matrix is code, not a wiki table. One config
snapshot is written into every run dir; its hash goes in PREREGISTRATION.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace

from .chrono import TIMESCALES

DAY = 86400.0
SEEDS: tuple[int, ...] = (0, 1, 2)


@dataclass(frozen=True)
class EngramConfig:
    base_model: str = "Qwen/Qwen2.5-3B-Instruct"
    timescales: tuple[int, ...] = TIMESCALES
    inject: str = "film"                # film | additive
    lora_rank: int = 8
    lora_targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    lora_lm_head: bool = True
    chi_channel: bool = True            # False = A1 control
    time_as_text: bool = False          # True = A2 control (timestamp in the prompt)
    scramble_facts: bool = False        # C4
    shuffle_time: bool = False          # C2
    constant_time: bool = False         # C3
    ordinal_tag: bool = False           # memory-order channel: [chi(tau) || order]
    ordinal_dim: int = 8
    temporal_margin_lambda: float = 0.0  # Phase 5: weight on the hinge margin loss (0 = off)
    temporal_margin_mu: float = 0.5      # hinge margin: want m_before < -mu, m_after > +mu
    temporal_margin_p: float = 0.5       # fraction of steps that add a margin term
    lr: float = 3e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    batch_size: int = 16       # episodes accumulated per optimizer step (joint fit, not chasing)
    conf_episode_p: float = 0.45  # fraction of episodes that are balanced current-value (contrastive)
    abstain_episode_p: float = 0.20  # fraction that are abstention (out-of-scope -> "I don't know")
    max_steps: int = 4000
    warmup_steps: int = 100
    ckpt_every: int = 200
    eval_every: int = 500
    keep_last: int = 3
    seed: int = 0
    window_days: int = 180
    n_update_pairs: int = 5      # W2 powered runs raise this to 25 for flip-metric power
    n_stable_pref: int = 20
    offset_holdout: tuple[float, float] = (5 * DAY, 9 * DAY)   # BENCHMARKS mechanism 1
    e2_layers: tuple[int, ...] = tuple(range(12, 25))
    e2_topk: int = 8
    e2_decay_lambda: float | None = None

    def hash(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True, default=list)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class ArmConfig:
    id: str
    isolates: str
    overrides: dict = field(default_factory=dict)

    def build(self, base: EngramConfig | None = None) -> EngramConfig:
        return replace(base or EngramConfig(), **self.overrides)


# ENGINEERING Section 8. Each arm isolates one variable.
ABLATIONS: tuple[ArmConfig, ...] = (
    # --- the channel: does time-in-weights do anything ---
    ArmConfig("E1", "headline: time-baked adapter", {}),
    ArmConfig("E1-ord", "time + memory-order tag (clock supported by arrival order)", {"ordinal_tag": True}),
    ArmConfig("E1-ord-shuf", "order kept, clock shuffled: does order carry it?", {"ordinal_tag": True, "shuffle_time": True}),
    ArmConfig("E1-margin", "Phase 5: temporal-margin hinge loss, no ordinal", {"temporal_margin_lambda": 0.25}),
    ArmConfig("E1-ord-margin", "ordinal + temporal-margin hinge (best shot at the flip)", {"ordinal_tag": True, "temporal_margin_lambda": 0.25}),
    ArmConfig("E1-ord-margin-lo", "ordinal + margin lambda=0.1", {"ordinal_tag": True, "temporal_margin_lambda": 0.1}),
    ArmConfig("E1-ord-margin-hi", "ordinal + margin lambda=0.5", {"ordinal_tag": True, "temporal_margin_lambda": 0.5}),
    ArmConfig("E1-ord-const", "ordinal, clock frozen: does order carry it? (Phase 8 control)", {"ordinal_tag": True, "constant_time": True}),
    ArmConfig("A1", "chi channel zeroed (THE ablation)", {"chi_channel": False}),
    ArmConfig("A2", "timestamps as text, channel off", {"chi_channel": False, "time_as_text": True}),
    ArmConfig("A-add", "additive injection vs FiLM (Corollary 1)", {"inject": "additive"}),
    # --- capacity / PEFT ---
    ArmConfig("A-rank2", "rank sweep", {"lora_rank": 2}),
    ArmConfig("A-rank16", "rank sweep", {"lora_rank": 16}),
    ArmConfig("A-rank32", "rank sweep", {"lora_rank": 32}),
    # --- control battery (falsification) ---
    ArmConfig("C2", "shuffled-time: any high-dim vector?", {"shuffle_time": True}),
    ArmConfig("C3", "constant-time: reads language not clock?", {"constant_time": True}),
    ArmConfig("C4", "scrambled-fact: templates not facts?", {"scramble_facts": True}),
)

ARMS_BY_ID = {a.id: a for a in ABLATIONS}
