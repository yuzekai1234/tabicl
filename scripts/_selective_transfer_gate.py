"""Support-side estimate of the evidence missing from an existing row state.

A draw assigned a readout from the opposite half of K can also choose a
gain with that same half. Hold out an audit quarter from its labels. Train
a linear surrogate for the existing information and measure the decrease
in residual squared error on the audit quarter. No audit label enters the
bank used to score the audit observations, for fixed K IDs and row states.
Use via study_selective_transfer_gate.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from tabicl._model._anchor_fold import FoldBank, FoldReadout
from tabicl._model._anchor_posterior import RowMessage


# ---- Gain estimates on visible support rows only
@dataclass
class Gain:
    """Audit statistics per receiving fold; the last position is the query rule."""

    marginal: Tensor
    conditional: Tensor
    coefficient: Tensor
    reliability: Tensor
    linear: Tensor

    def weights(self, mode: str, msg: RowMessage) -> Tensor:
        """Assign a support-only gain to all receivers, including new queries."""
        if mode not in ("marginal", "conditional", "coefficient") or msg.fold_order is None:
            raise ValueError("Unrecognized gain or absent support masks")
        values = getattr(self, mode)
        out = values[2].expand(len(msg.scores)).clone()
        for i, ids in enumerate(msg.fold_order.tensor_split(2)):
            out[ids] = values[i]
        return out[None, :, None]


def _importance(y: Tensor, population: Tensor) -> Tensor:
    mass = torch.bincount(y.long(), minlength=len(population))
    weights = (population.float() / mass.clamp_min(1))[y.long()]
    return weights / weights.sum().clamp_min(1.e-8)


def _moments(e: Tensor, r: Tensor, weights: Tensor) -> Tensor:
    return torch.stack(((e.square().sum(1) * weights).sum(), ((e * r).sum(1) * weights).sum(),
                        (r.square().sum(1) * weights).sum()))


def _fit_residuals(
    hidden: Tensor,
    labels: Tensor,
    probabilities: Tensor,
    population: Tensor,
    train: Tensor,
    audit: Tensor,
) -> Tensor:
    """Return error, alignment and innovation energy without training a deep probe."""
    if not len(train) or not len(audit) or len(hidden) != len(labels) or probabilities.shape[0] != len(labels):
        raise ValueError("Need training rows and a separate audit")
    c = probabilities.size(1)
    target = torch.cat((F.one_hot(labels.long(), c).float(), probabilities.float()), 1)
    h = hidden.float()
    weights = _importance(labels[train], population)[:, None]
    evaluate = _importance(labels[audit], population)
    mu = (weights * target[train]).sum(0)
    loc = (weights * h[train]).sum(0)
    x = h[train] - loc
    value = target[train] - mu
    xt = (x * weights).T
    gram = xt @ x
    ridge = gram.diagonal().mean().clamp_min(1.e-8)
    gram.diagonal().add_(ridge)
    proj = torch.linalg.solve_ex(gram, xt @ value).result
    raw = target[audit] - mu
    cond = raw - (h[audit] - loc) @ proj
    return torch.stack([_moments(*z.chunk(2, dim=1), evaluate) for z in (raw, cond)])


def _gain(stats: Tensor) -> Gain:
    if stats.shape != (2, 2, 3):
        raise ValueError("Expected two audits of two baselines and three moments")
    e, er, r = torch.cat((stats, stats.mean(0, keepdim=True)), 0).unbind(-1)
    gain = ((2. * er - r) / e.clamp_min(1.e-8)).clamp(0., 1.).sqrt()
    coefficient = (er[:, 1] / r[:, 1].clamp_min(1.e-8)).clamp(0., 1.)
    reliability = (er[:, 0] / r[:, 0].clamp_min(1.e-8)).clamp(0., 1.)
    linear = 1. - e[:, 1] / e[:, 0].clamp_min(1.e-8)
    return Gain(gain[:, 0], gain[:, 1], coefficient, reliability, linear)


# ---- Nested masks; do not reuse the estimated scores from the opposite fold
@dataclass
class Audit:
    """Two small support audits, independent of target queries and their count."""

    order: Tensor
    samples: list[tuple[Tensor, Tensor, Tensor, Tensor]]

    @classmethod
    @torch.no_grad()
    def build(cls, bank: FoldBank, order: Tensor, classes: int, extra: Tensor | None = None) -> Audit:
        """Each audit scores held rows with all their votes and target-fold votes hidden."""
        y = bank.y
        if len(order) < 8 or order.shape != y.shape:
            raise ValueError("Need at least eight active supports")
        u = torch.bincount(bank.geometry.calibration.y.long(), minlength=classes)
        items = []
        first, second = order.tensor_split(2)
        for held, source in ((first, second), (second, first)):
            train, audit = source.tensor_split(2)
            features = bank.training(torch.cat((held, audit)))
            if extra is not None:
                features = torch.cat((features, extra), dim=2)
            reader = FoldReadout.fit(features[train], y[train], u, len(y))
            # Only retain predictions on rows available to this audit.
            prob = reader.apply(features[source]).softmax(1)
            count = torch.bincount(y[train].long(), minlength=classes)
            population = u.float() + count * (len(y) / len(train))
            items.append((source, y[source], prob, population))
        return cls(order, items)

    @torch.no_grad()
    def estimate(self, hidden: Tensor) -> Gain:
        """Use pre-label-addition H as a linear proxy, never as a full neural teacher."""
        if hidden.ndim != 2 or len(hidden) != len(self.order):
            raise ValueError("Use only the active row states")
        metrics = []
        with torch.autocast(hidden.device.type, enabled=False):
            for source, y, prob, population in self.samples:
                fit, test = torch.arange(len(y), device=hidden.device).tensor_split(2)
                metrics.append(_fit_residuals(hidden[source], y, prob, population, fit, test))
        return _gain(torch.stack(metrics))
