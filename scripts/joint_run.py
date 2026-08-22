"""Joint semantic-temporal routing experiment (Omar work order J7-J13).

Staged training on ONE model: oracle-value fit -> semantic calibration -> temporal
calibration -> joint fine-tune, then the full evaluation matrix, ablations, and
deletion tests on held-out paraphrases and held-out times, across seeds.

    python scripts/joint_run.py --seeds 0,1,2 --device cuda
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from engram.config import EngramConfig
from engram.data.joint_facts import JointData
from engram.model_e3_qwen import JointEngramQwen


def _match(out, value):
    o = out.lower()
    return value.lower().strip() in o


# ---- training stages -------------------------------------------------------
def _opt(params, lr):
    return torch.optim.AdamW([p for p in params if p.requires_grad], lr=lr)


def train_oracle_values(m, data, steps, seed):
    """J7: fit each (a,v) value unit with its gold route forced open."""
    ex = data.examples("train", "train")
    opt = _opt([m.bank.U, m.bank.V], 3e-3)
    rng = np.random.default_rng(seed)
    for s in range(steps):
        opt.zero_grad(set_to_none=True)
        for _ in range(8):
            a, q, v, ans, tau = ex[rng.integers(len(ex))]
            u = m.bank.unit_index(a, v)
            (m.loss(q, ans, tau, force=u) / 8).backward()
        opt.step()
        if s % 50 == 0:
            print(f"  J7 oracle {s}", flush=True)


def calibrate_semantics(m, data, steps, seed):
    """J8: p_sem attribute cross-entropy (no timestamps in the query)."""
    ex = data.examples("train", "train")
    opt = _opt([m.bank.c, m.bank.log_Ts], 5e-3)
    rng = np.random.default_rng(seed + 1)
    for s in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = 0.0
        for _ in range(16):
            a, q, v, ans, tau = ex[rng.integers(len(ex))]
            _, p_sem, _ = m.bank.gate(m._e_q(q), tau)
            loss = loss - torch.log(p_sem[a] + 1e-9) / 16
        loss.backward(); opt.step()
        if s % 50 == 0:
            print(f"  J8 sem {s}", flush=True)


def calibrate_time(m, data, steps, seed):
    """J9: p_time version cross-entropy + pairwise margin across boundaries."""
    ex = [e for e in data.examples("train", "train") if data.n_versions(e[0]) > 1]
    opt = _opt([m.bank.w_t.weight, m.bank.w_t.bias, m.bank.log_Tt], 5e-3)
    rng = np.random.default_rng(seed + 2)
    for s in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = 0.0
        for _ in range(16):
            a, q, v, ans, tau = ex[rng.integers(len(ex))]
            gu = m.bank.unit_index(a, v)
            _, _, p_time = m.bank.gate(m._e_q(q), tau)
            loss = loss - torch.log(p_time[gu] + 1e-9) / 16
        loss.backward(); opt.step()
        if s % 50 == 0:
            print(f"  J9 time {s}", flush=True)


def joint_finetune(m, data, steps, seed):
    """J10: activate the factorized gate; answer + sem-route + time-route + sparse."""
    ex = data.examples("train", "train")
    opt = _opt([m.bank.U, m.bank.V, m.bank.c, m.bank.w_t.weight, m.bank.w_t.bias,
                m.bank.log_Ts, m.bank.log_Tt], 1e-3)
    rng = np.random.default_rng(seed + 3)
    for s in range(steps):
        opt.zero_grad(set_to_none=True)
        for _ in range(8):
            a, q, v, ans, tau = ex[rng.integers(len(ex))]
            gu = m.bank.unit_index(a, v)
            ans_loss = m.loss(q, ans, tau)                      # sets gate differentiably
            p_sem = m.bank._p_sem_cache
            p_time = m.bank._p_time_cache
            g = m.bank._g
            loss = (ans_loss
                    - 0.5 * torch.log(p_sem[a] + 1e-9)
                    - 0.5 * torch.log(p_time[gu] + 1e-9)
                    - 0.1 * torch.log(g[gu] + 1e-9)) / 8
            loss.backward()
        opt.step()
        if s % 50 == 0:
            print(f"  J10 joint {s}", flush=True)


# ---- evaluation matrix -----------------------------------------------------
@torch.no_grad()
def evaluate(m, data, q_split="test", t_split="test", answer_em=True, skip=None):
    """Metrics over held-out (q, tau). skip: unit indices to exclude (deleted units are
    auto-excluded via alive), so post-deletion this measures RETAINED accuracy."""
    skip = skip or set()
    ex = data.examples(q_split, t_split)
    sem = temp = joint = ans = n = 0
    mass = 0.0
    for a, q, v, ansval, tau in ex:
        gu = m.bank.unit_index(a, v)
        if gu < 0 or gu in skip or not bool(m.bank.alive[gu]):
            continue
        vidx = [i for i in range(m.bank.n_units)
                if int(m.bank.attr_id[i]) == a and bool(m.bank.alive[i]) and i not in skip]
        if not vidx:
            continue
        g, p_sem, p_time = m.bank.gate(m._e_q(q), tau)
        sem += int(p_sem.argmax().item() == a)
        temp += int(vidx[int(p_time[vidx].argmax())] == gu)        # temporal top-1 given gold attribute
        joint += int(g.argmax().item() == gu)
        mass += float(g[gu])
        if answer_em:
            ans += int(_match(m.generate(q, tau), ansval.strip()))
        n += 1
    n = max(1, n)
    return {"sem": round(sem / n, 4), "temporal": round(temp / n, 4), "joint": round(joint / n, 4),
            "answer_em": round(ans / n, 4) if answer_em else None, "gold_mass": round(mass / n, 4), "n": n}


@torch.no_grad()
def clock_shift(m, data):
    """Same held-out query across adjacent validity intervals -> the correct version flips."""
    ok = n = 0
    for a in range(data.n_attr):
        if data.n_versions(a) < 2:
            continue
        for q in data.queries(a, "test"):
            for v in range(data.n_versions(a) - 1):
                t_hi = data.taus(a, v, "test")
                t_lo = data.taus(a, v + 1, "test")
                if not t_hi or not t_lo:
                    continue
                a1 = m.generate(q, t_hi[0]); a2 = m.generate(q, t_lo[0])
                ok += int(_match(a1, data.values[a][v]) and _match(a2, data.values[a][v + 1]))
                n += 1
    return round(ok / max(1, n), 4)


@torch.no_grad()
def deletion_test(m, data):
    """J12: delete a version and an attribute; measure deleted recall + retained-vs-pre drop.
    Retained accuracy is measured on the SAME retained set before and after deletion."""
    DAY = 86400.0
    # (a) delete one historical version of attribute 0 (city v0 = Boston)
    del_a, del_v = 0, 0
    del_u = m.bank.unit_index(del_a, del_v)
    tau_del = (data.taus(del_a, del_v, "test") or [60 * DAY])[0]
    ret_before_v = evaluate(m, data, skip={del_u})["answer_em"]              # retained set, before
    m.bank.delete_version(del_a, del_v)
    del_recall = float(np.mean([_match(m.generate(q, tau_del), data.values[del_a][del_v])
                                for q in data.queries(del_a, "test")]))
    ret_after_v = evaluate(m, data)["answer_em"]                            # dead auto-skipped
    # (b) delete a whole single-version attribute (attr 4 = car)
    del_attr = 4
    attr_u = {m.bank.unit_index(del_attr, 0)}
    ret_before_a = evaluate(m, data, skip=attr_u | {del_u})["answer_em"]
    m.bank.delete_attribute(del_attr)
    del_attr_recall = float(np.mean([_match(m.generate(q, 60 * DAY), data.values[del_attr][0])
                                     for q in data.queries(del_attr, "test")]))
    ret_after_a = evaluate(m, data)["answer_em"]
    return {"deleted_version_recall": round(del_recall, 4),
            "retain_before_v": round(ret_before_v, 4), "retain_after_v": round(ret_after_v, 4),
            "retain_drop_v": round(ret_before_v - ret_after_v, 4),
            "deleted_attribute_recall": round(del_attr_recall, 4),
            "retain_before_a": round(ret_before_a, 4), "retain_after_a": round(ret_after_a, 4),
            "retain_drop_a": round(ret_before_a - ret_after_a, 4)}


# ---- ablations -------------------------------------------------------------
@torch.no_grad()
def ablation_routes(m, data):
    """Report joint accuracy under shuffled/constant-time and oracle routes (subset of J11)."""
    ex = data.examples("test", "test")
    res = {}
    for name in ["full", "shuffled_time", "constant_time", "oracle_sem", "oracle_temporal"]:
        joint = 0
        for a, q, v, ansval, tau in ex:
            gu = m.bank.unit_index(a, v)
            if name == "constant_time":
                tau_use = 0.0
            elif name == "shuffled_time":
                tau_use = float(np.random.default_rng(gu).uniform(0, 400 * 86400.0))
            else:
                tau_use = tau
            g, p_sem, p_time = m.bank.gate(m._e_q(q), tau_use)
            if name == "oracle_sem":
                ps = torch.zeros_like(p_sem); ps[a] = 1.0
                g = ps[m.bank.attr_id] * p_time
            if name == "oracle_temporal":
                pt = torch.zeros_like(p_time); pt[gu] = 1.0
                g = p_sem[m.bank.attr_id] * pt
            joint += int(g.argmax().item() == gu)
        res[name] = round(joint / len(ex), 4)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--base-model", default=None)
    ap.add_argument("--j7", type=int, default=250)
    ap.add_argument("--j8", type=int, default=150)
    ap.add_argument("--j9", type=int, default=200)
    ap.add_argument("--j10", type=int, default=250)
    a = ap.parse_args()

    all_res = []
    for seed in [int(s) for s in a.seeds.split(",")]:
        torch.manual_seed(seed); np.random.seed(seed)
        data = JointData(seed)
        cfg = EngramConfig(seed=seed, base_model=a.base_model or EngramConfig().base_model)
        m = JointEngramQwen(cfg, data, a.device)
        print(f"=== seed {seed}: {data.n_attr} attrs, {len(data.units)} units ===", flush=True)
        train_oracle_values(m, data, a.j7, seed)
        calibrate_semantics(m, data, a.j8, seed)
        calibrate_time(m, data, a.j9, seed)
        joint_finetune(m, data, a.j10, seed)

        ev = evaluate(m, data)
        ev["clock_shift"] = clock_shift(m, data)
        ev["ablations"] = ablation_routes(m, data)
        ev["deletion"] = deletion_test(m, data)     # mutates the bank -> run last
        ev["seed"] = seed
        print("JOINT RESULT:", json.dumps(ev), flush=True)
        all_res.append(ev)
        del m
        if a.device == "cuda":
            torch.cuda.empty_cache()

    def agg(k):
        xs = [r[k] for r in all_res if r.get(k) is not None]
        return round(float(np.mean(xs)), 4) if xs else None
    summary = {"seeds": [r["seed"] for r in all_res], "n_seeds": len(all_res),
               "sem": agg("sem"), "temporal": agg("temporal"), "joint": agg("joint"),
               "answer_em": agg("answer_em"), "clock_shift": agg("clock_shift"),
               "gold_mass": agg("gold_mass"), "per_seed": all_res}
    Path("reports").mkdir(exist_ok=True)
    Path("reports/joint_routing.json").write_text(json.dumps(summary, indent=2))
    print("\n=== JOINT SUMMARY ===")
    print(json.dumps({k: summary[k] for k in ["n_seeds", "sem", "temporal", "joint", "answer_em", "clock_shift", "gold_mass"]}, indent=2))
