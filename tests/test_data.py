"""Data-layer tests (CPU, fast). No torch."""
import numpy as np
import pytest

from engram.chrono import encode, CHI_DIM, TIMESCALES, age_phase
from engram.config import EngramConfig, ARMS_BY_ID
from engram.data.facts import build_persona_facts, validate, current_value, DAY
from engram.data.episodes import sample_offset, in_holdout, sample_episode
from engram.data.chrono_recall import build_chrono_recall, summary
from engram.data.manifest import manifest


# ---- chrono ----
def test_chi_dim_and_determinism():
    v = encode(12345.0)
    assert v.shape == (CHI_DIM,) == (31,)
    assert np.allclose(encode(12345.0), v)
    assert len(TIMESCALES) == 15


def test_prop1_bilinear_age():
    """MATH Prop 1: chi_k(tau_q - t_i) reconstructs from a bilinear map. Verified elsewhere
    to 8e-10; here as a guard on the canonical encoder."""
    rng = np.random.default_rng(0)
    tq = rng.uniform(0, 180 * DAY, 500)
    ti = rng.uniform(0, 180 * DAY, 500)
    for k in range(15):
        a, b = tq / TIMESCALES[k], ti / TIMESCALES[k]
        sin_d = np.sin(a) * np.cos(b) - np.cos(a) * np.sin(b)
        s, _ = age_phase(tq, ti, k)
        assert np.max(np.abs(sin_d - s)) < 1e-8


# ---- facts ----
def test_facts_deterministic_and_valid():
    a = build_persona_facts(seed=0)
    b = build_persona_facts(seed=0)
    validate(a, expected_n=100)
    assert manifest([f.__dict__ for f in a]) == manifest([f.__dict__ for f in b])
    assert len(a) == 100


def test_facts_scale_up_update_pairs():
    """W2: more update pairs for flip-metric power, still deterministic + valid."""
    big = build_persona_facts(seed=0, n_updates=25, n_stable=20)
    validate(big)
    pairs = [f for f in big if f.conflicts_with is not None]
    assert len(pairs) == 25
    assert len(big) == 20 + 20 + 50 + 25 + 25  # identity+stable+2*updates+rel+event


def test_facts_seed_changes_times_not_schema():
    a = build_persona_facts(seed=0)
    b = build_persona_facts(seed=1)
    assert [f.attribute for f in a] == [f.attribute for f in b]        # same schema
    assert [f.t_i for f in a] != [f.t_i for f in b]                    # different times


def test_update_pairs_and_current_value():
    facts = build_persona_facts(seed=0)
    upds = [f for f in facts if f.conflicts_with is not None]
    assert len(upds) == 5
    for f in upds:
        old = facts[f.conflicts_with]
        assert old.t_i <= f.t_i and old.superseded
        # current value after the new fact is the new value
        assert current_value(facts, f.attribute, f.t_i) == f.answer
        # before the new fact it was the old value
        assert current_value(facts, f.attribute, old.t_i) == old.answer


# ---- episodes ----
def test_offset_never_in_holdout():
    facts = build_persona_facts(seed=0)
    cfg = EngramConfig()
    rng = np.random.default_rng(0)
    for f in facts:
        for _ in range(20):
            tq = sample_offset(f.t_i, rng, cfg.window_days, cfg.offset_holdout)
            assert tq > f.t_i
            assert not in_holdout(tq, f.t_i, cfg.offset_holdout)


def test_episode_shapes():
    facts = build_persona_facts(seed=0)
    rng = np.random.default_rng(0)
    for f in facts[:20]:
        p, a, tq, kind, version = sample_episode(f, rng, 180, EngramConfig().offset_holdout)
        assert p and a and tq > f.t_i and kind in {"recall", "temporal"}
        assert version == f.version


# ---- chrono_recall ----
def test_chrono_recall_125_and_gold_computable():
    facts = build_persona_facts(seed=0)
    items = build_chrono_recall(facts, seed=0)
    s = summary(items)
    assert sum(s.values()) == 125
    for fam in ("T-ABS", "T-REL", "T-ORD", "T-CONF", "T-AGE"):
        assert s[fam] == 25
    # every item has a computable, non-null gold
    for it in items:
        g = it["gold"]
        assert any(v is not None for v in g.values()), f"null gold in {it['family']}"
        assert it["tau_now"] > 0


def test_chrono_recall_ordering_gold_correct():
    facts = build_persona_facts(seed=0)
    for it in build_chrono_recall(facts, seed=0):
        if it["family"] == "T-ORD":
            a, b = facts[it["meta"]["a"]], facts[it["meta"]["b"]]
            expect = "before" if a.t_i < b.t_i else "after"
            assert it["gold"]["label"] == expect


# ---- config / arms ----
def test_arm_registry_builds():
    base = EngramConfig()
    assert ARMS_BY_ID["A1"].build(base).chi_channel is False
    assert ARMS_BY_ID["A2"].build(base).time_as_text is True
    assert ARMS_BY_ID["A-add"].build(base).inject == "additive"
    assert base.hash() == EngramConfig().hash()   # deterministic


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-q"]))
