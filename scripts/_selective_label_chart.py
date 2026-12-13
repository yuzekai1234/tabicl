"""Transport probability innovations using real labels on the opposite fold.

The direction is estimated from observed labels instead of the same logits
used to request a correction. No class embedding, label, selected ID or
transformer parameter is changed. See study_selective_label_chart.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from _selective_signal import _strength
from tabicl._model._anchor_posterior import RowMessage


# ---- Linear projection on a real, label-visible reference set
MODES = ("bayes", "label", "metric", "conditional", "selfprob", "mean", "wrong")


def _ridge(x: Tensor, q: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Factor the regularized covariance once for a multi-output contrast."""
    gram = x.T @ x / len(x)
    gram.diagonal().add_(gram.diagonal().mean().clamp_min(1.e-8))
    cross = x.T @ q / len(x)
    return torch.linalg.solve_ex(gram, cross).result, gram, cross


def _inverse(read: Tensor, cross: Tensor) -> Tensor:
    g = read.T @ cross
    g = .5 * (g + g.T)
    g.diagonal().add_(.1 * g.diagonal().mean().clamp_min(1.e-6))
    return torch.linalg.solve_ex(g, cross.T).result


@dataclass
class Chart:
    """Map from empirical class-probability contrasts to a row displacement."""

    location: Tensor
    read: Tensor
    cross: Tensor
    scale: Tensor
    mean: Tensor
    euclidean: Tensor
    metric: Tensor

    @classmethod
    @torch.no_grad()
    def fit(cls, h: Tensor, y: Tensor, c: int) -> Chart:
        """Train only on the label-visible part of the active rows."""
        if h.ndim != 2 or len(h) < 2 or y.shape != (len(h),) or not 2 <= c <= 10:
            raise ValueError("Expected labeled support rows")
        with torch.autocast(h.device.type, enabled=False):
            center = h.float().mean(0)
            label = F.one_hot(y.long(), c).float()
            mean = label.mean(0)
            scale = mean.clamp_min(1. / len(y)).rsqrt()
            read, _, cross = _ridge(h.float() - center, (label - mean) * scale)
            return cls(center, read, cross, scale, mean, _inverse(read, read), _inverse(read, cross))

    @torch.no_grad()
    def corrections(
        self, h: Tensor, prob: Tensor, target: Tensor, scores: Tensor, strength: Tensor,
    ) -> dict[str, Tensor]:
        """Subtract a linear baseline in label or probability space.

        The baseline fitted to prob receives receiver coordinates and their
        cross-fitted probabilities but no labels. A query is never used to fit
        this baseline or its scale. The class-mean response has a zero column
        whenever a reference class is absent.
        """
        with torch.autocast(h.device.type, enabled=False):
            loc = h.float().mean(0)
            center = prob.mean(0)
            p_read, _, p_cross = _ridge(h.float() - loc, (prob - center) * self.scale)
            raw = (scores - center) * self.scale
            innovation = raw - (target.float() - loc) @ p_read
            conditional = raw - (target.float() - self.location) @ self.read
            return dict(
                mean=raw @ self.cross.T,
                bayes=innovation @ self.cross.T,
                label=strength * (innovation @ self.euclidean),
                metric=strength * (innovation @ self.metric),
                conditional=strength * (conditional @ self.metric),
                selfprob=strength * (innovation @ _inverse(p_read, p_cross)),
            )


@torch.no_grad()
def _all(hidden: Tensor, y: Tensor, msg: RowMessage) -> dict[str, Tensor]:
    k, order = msg.active, msg.fold_order
    if (k < 4 or hidden.ndim != 3 or hidden.shape[:2] != (1, len(msg.scores)) or len(hidden[0]) < k
            or order is None or order.shape != (k,) or y.shape != (k,)):
        raise ValueError("Need both support folds and labels")
    h, z = hidden[0], msg.scores.float()
    p = z.softmax(-1)
    out = {key: h.new_empty(h.shape, dtype=torch.float32) for key in MODES}
    first, second = order.tensor_split(2)
    rows = torch.arange(len(h), device=h.device)
    for exposed, ref, targets in ((first, second, second), (second, first, first), (rows[:k], rows[:k], rows[k:])):
        if not len(targets):
            continue
        scale = _strength(z[ref]).sqrt()
        charts = Chart.fit(h[exposed], y[exposed], p.size(1))
        arms = charts.corrections(h[ref], p[ref], h[targets], p[targets], scale)
        # Negative control, keeps the exposed class frequencies unchanged.
        placebo = Chart.fit(h[exposed], y[exposed].roll(1), p.size(1))
        arms["wrong"] = placebo.corrections(h[ref], p[ref], h[targets], p[targets], scale)["metric"]
        for key, value in arms.items():
            out[key][targets] = value
    return {key: msg.gain * value[None] for key, value in out.items()}
