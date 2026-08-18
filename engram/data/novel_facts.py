"""NovelFacts: synthetic facts the base model provably cannot know.

For the forgetting demonstration (E2). Each fact is a random entity-attribute-value
association with high-entropy values (codes, coined words), so a frozen base model's
recall is ~0 and any correct answer is attributable to the engram bank alone. That
isolates deletion: delete a unit, recall of that fact must collapse to base level
while others are untouched.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

DAY = 86400.0

ENTITIES = ["Zephyr Quorra", "the Nimbus project", "Vault K7", "the Halcyon unit",
            "Operator Vane", "the Cinder ledger", "Warden Solace", "the Pyrite archive",
            "Courier Wren", "the Obsidian relay", "Marshal Dune", "the Verdant cache",
            "Sentinel Ostra", "the Cobalt registry", "Envoy Thalassa", "the Ember vault",
            "Keeper Lyros", "the Quartz manifest", "Ranger Ophira", "the Sable dossier"]
ATTRS = ["access code", "vault key", "call sign", "clearance phrase", "locker number",
         "route cipher", "badge id", "pass token"]


def _value(rng) -> str:
    kind = rng.integers(3)
    if kind == 0:
        return f"{rng.choice(list('QXZKVJ'))}{rng.choice(list('79351'))}-{rng.integers(1000,9999)}"
    if kind == 1:
        a = rng.choice(["plum", "otter", "flint", "vesper", "onyx", "larch", "gale", "myrrh"])
        b = rng.choice(["harbor", "cinder", "quartz", "wren", "dcove", "brisk", "thorn", "lume"])
        return f"{a}-{b}-{rng.integers(10,99)}"
    return f"{rng.integers(100,999)}-{rng.choice(list('ABCDEFGH'))}{rng.choice(list('JKLMNP'))}"


@dataclass(frozen=True)
class Fact:
    id: int
    category: str
    attribute: str
    text: str
    question: str
    answer: str
    t_i: float
    entities: tuple = ()
    conflicts_with: int | None = None
    superseded: bool = False
    linking_group: str | None = None


def build_novel_facts(n: int = 60, seed: int = 0, window_days: int = 180) -> list[Fact]:
    rng = np.random.default_rng(seed)
    facts, used = [], set()
    for i in range(n):
        while True:
            ent = ENTITIES[rng.integers(len(ENTITIES))]
            attr = ATTRS[rng.integers(len(ATTRS))]
            if (ent, attr) not in used:
                used.add((ent, attr)); break
        val = _value(rng)
        t_i = float(rng.uniform(0, window_days * DAY))
        facts.append(Fact(i, "novel", f"{ent}|{attr}",
                          f"{ent}'s {attr} is {val}.",
                          f"What is {ent}'s {attr}?", val, t_i, (ent,)))
    return facts
