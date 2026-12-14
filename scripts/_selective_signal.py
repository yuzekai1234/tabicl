"""Control how small support-posterior contrasts translate into hidden motion.

Used by study_selective_signal_strength.py. The relative ridge in the original
pullback cancels uniform nonzero score rescaling up to numerical floors. Two
controls restore continuity at weak signal, without using any query statistics.
"""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import Tensor

from tabicl._model._anchor_posterior import Pullback, RowMessage


# ---- Support-only shrinkage
VARIANTS = ("resolution", "variance", "absolute", "combined")


def _strength(z: Tensor) -> Tensor:
    """Ratio of predicted probability dispersion to label dispersion at its mean."""
    if z.ndim != 2 or not len(z) or z.size(1) < 2:
        raise ValueError("Need a support score matrix with at least two classes")
    p = z.float().softmax(-1)
    mean = p.mean(0)
    explained = (p - mean).square().sum(1).mean()
    total = (mean * (1. - mean)).sum()
    # This ratio describes probabilities, not ground-truth reliability.
    return (explained / total.clamp_min(1.e-8)).clamp(0., 1.)


def _regularize(chart: Pullback, energy: Tensor) -> Pullback:
    w = chart.read
    gram = w.T @ w
    relative = .1 * gram.diagonal().mean().clamp_min(1.e-6)
    absolute = (w.size(1) - 1) / energy.clamp_min(1.e-6)
    gram.diagonal().add_(relative + absolute)
    return replace(chart, write=torch.linalg.solve_ex(gram, w.T).result)


@torch.no_grad()
def _chart(
    train: Tensor, scores: Tensor, target: Tensor, observed: Tensor, rule: str,
) -> tuple[Tensor, Tensor]:
    with torch.autocast(train.device.type, enabled=False):
        if rule not in VARIANTS:
            raise ValueError("Unknown signal rule")
        chart = Pullback.fit(train, scores)
        ratio = _strength(scores)
        if rule in ("absolute", "combined"):
            energy = (train.float() - chart.center).square().sum(1).mean()
            chart = _regularize(chart, energy)
        gain = ratio.sqrt() if rule in ("resolution", "combined") else ratio if rule == "variance" else 1.
        return gain * chart.message(target, observed), ratio


@torch.no_grad()
def _write(h: Tensor, msg: RowMessage, rule: str) -> tuple[Tensor, dict]:
    """Retain the two disjoint calibration folds; estimate query scale from K alone."""
    k, order, z = msg.active, msg.fold_order, msg.scores
    if (h.ndim != 3 or h.shape[:2] != (1, len(z)) or not 2 <= k < len(z)
            or order is None or order.shape != (k,)):
        raise ValueError("Invalid paired fold layout")
    x = h[0]
    d = torch.empty_like(x, dtype=torch.float32)
    fractions = []
    for part in order.tensor_split(2):
        t, s = x[part], z[part]
        d[part], ratio = _chart(t, s, t, s, rule)
        fractions.append(ratio)
    d[k:], ratio = _chart(x[:k], z[:k], x[k:], z[k:], rule)
    d = msg.gain * d
    info = dict(support_variation=float(torch.stack(fractions).mean()), query_variation=float(ratio))
    return d[None], info


def _relative(h: Tensor, d: Tensor, k: int) -> dict:
    center = h[:, :k].float().mean(1, keepdim=True)
    result = {}
    for name, sl in (("support", slice(0, k)), ("query", slice(k, None))):
        a = d[:, sl].float().square().sum()
        b = (h[:, sl].float() - center).square().sum()
        result[name + "_dose"] = float((a / b.clamp_min(1.e-12)).sqrt())
    return result
