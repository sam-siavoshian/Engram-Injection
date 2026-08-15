"""Deterministic scorers (BENCHMARKS Part F)."""
from __future__ import annotations

import re


def normalize(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^\w\s]", "", s)
    return re.sub(r"\s+", " ", s)


def match(pred: str, gold: str) -> bool:
    """Answer-span containment either direction, after normalization."""
    p, g = normalize(pred), normalize(gold)
    if not g:
        return False
    return g in p or p in g


def band_f1(pred_ids: set[int], gold_ids: set[int]) -> float:
    if not gold_ids and not pred_ids:
        return 1.0
    if not pred_ids or not gold_ids:
        return 0.0
    tp = len(pred_ids & gold_ids)
    if tp == 0:
        return 0.0
    prec, rec = tp / len(pred_ids), tp / len(gold_ids)
    return 2 * prec * rec / (prec + rec)
