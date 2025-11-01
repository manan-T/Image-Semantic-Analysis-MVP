from __future__ import annotations

import numpy as np


def _as_int(arr) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype == bool:
        return a.astype(np.uint8)
    if not np.issubdtype(a.dtype, np.integer):
        return (a > 0).astype(np.uint8)
    return a


def _labels(y_true: np.ndarray, y_pred: np.ndarray):
    labs = np.union1d(np.unique(y_true), np.unique(y_pred))
    if labs.size == 1 and labs[0] == 0:
        return np.array([0], dtype=labs.dtype), True  # all background
    return labs[labs != 0], False


def dice_score(y_true, y_pred) -> float:
    yt, yp = _as_int(y_true), _as_int(y_pred)
    labels, all_bg = _labels(yt, yp)
    if all_bg:
        return 1.0
    scores = []
    for c in labels:
        t = yt == c
        p = yp == c
        inter = int(np.logical_and(t, p).sum())
        s = int(t.sum() + p.sum())
        d = (2.0 * inter) / s if s > 0 else 1.0  # no epsilon when s>0 → exact 1.0 when inter*2 == s
        scores.append(d)
    return float(np.mean(scores)) if scores else 1.0


def miou(y_true, y_pred) -> float:
    yt, yp = _as_int(y_true), _as_int(y_pred)
    labels, all_bg = _labels(yt, yp)
    if all_bg:
        return 1.0
    scores = []
    for c in labels:
        t = yt == c
        p = yp == c
        inter = int(np.logical_and(t, p).sum())
        union = int(np.logical_or(t, p).sum())
        j = inter / union if union > 0 else 1.0  # exact when masks match
        scores.append(j)
    return float(np.mean(scores)) if scores else 1.0


__all__ = ["dice_score", "miou"]
