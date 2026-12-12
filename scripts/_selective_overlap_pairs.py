"""Explain AUROC changes by *exact* support overlaps without changing inference.

Use with study_selective_overlap_pairs.py. Three strata are defined by
feature matching only. Their denominators are model-independent. AUC
allocates one unit to each positive/negative pair, with half credit for
equal scores. No dense query by query array is formed.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from tabicl._model._anchor_equality import EqualRows


# ---- Ordered by priority. A K match takes precedence over any other match.
STRATA = ("new", "omitted", "active")
MEASURES = ("fraction", "mass", "auc", "ll")
COLS = [f"{name}_{field}" for name in STRATA for field in MEASURES]


@torch.no_grad()
def _zones(support: Tensor, ids: Tensor, query: Tensor, seed: int) -> np.ndarray:
    """Compute support overlap on the exact encoded vectors given to the model."""
    if (len(ids) >= len(support) or ids.ndim != 1 or not len(ids) or ids.dtype != torch.long
            or ids.min() < 0 or ids.max() >= len(support) or ids.unique().numel() != len(ids)):
        raise ValueError("Expected a proper active subset")
    mask = torch.zeros(len(support), device=ids.device, dtype=torch.long)
    mask[ids] = 1
    # The artificial classes encode membership. No real labels are used.
    counts = EqualRows.build(support, mask, 2, seed).counts(query)
    result = (counts.sum(1) > 0).long() + (counts[:, 1] > 0).long()
    return result.cpu().numpy()


def _pairs(target: np.ndarray, scores: np.ndarray, zones: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Partition a single binary AUROC into increments of a nested comparison."""
    if target.dtype != bool or scores.shape != target.shape or target.shape != zones.shape or target.ndim != 1:
        raise ValueError("Expected one binary target and one scalar score per row")
    total = int(target.sum()) * int((~target).sum())
    if not total or not np.isfinite(scores).all() or not np.isin(zones, np.arange(3)).all():
        raise ValueError("Invalid scores, overlap strata or binary task")
    mass, result = np.zeros(3), np.zeros(3)
    for i in range(3):
        pos = scores[target & (zones == i)]
        if not len(pos):
            continue
        for j in range(3):
            neg = np.sort(scores[(~target) & (zones == j)])
            if not len(neg):
                continue
            rank = np.searchsorted(neg, pos, side="left") + np.searchsorted(neg, pos, side="right")
            mass[max(i, j)] += len(pos) * len(neg) / total
            result[max(i, j)] += rank.sum(dtype=np.float64) / (2 * total)
    return mass, result


def _breakdown(
    y: np.ndarray, classes: np.ndarray, proba: np.ndarray, all_classes: np.ndarray, zones: np.ndarray,
) -> dict:
    """Follow eval_clf.metrics including clipping, renormalization and present classes."""
    yi = np.searchsorted(all_classes, y)
    p = np.zeros((len(y), len(all_classes)))
    p[:, np.searchsorted(all_classes, classes)] = proba
    p = np.clip(p, 1e-15, None)
    p /= p.sum(1, keepdims=True)
    ll = -np.log(p[np.arange(len(y)), yi])
    present = np.unique(yi)
    if len(all_classes) == 2:
        mass, credit = _pairs(yi == 1, p[:, 1], zones)
    else:
        normalized = p[:, present] / p[:, present].sum(1, keepdims=True)
        terms = [_pairs(yi == c, normalized[:, i], zones) for i, c in enumerate(present)]
        mass, credit = np.mean(terms, axis=0)
    rows = []
    for i, name in enumerate(STRATA):
        take = zones == i
        values = (take.mean(), mass[i], credit[i], ll[take].sum() / len(y))
        rows.extend(values)
    return dict(zip(COLS, rows))
