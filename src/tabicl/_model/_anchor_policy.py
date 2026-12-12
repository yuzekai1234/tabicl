"""Choose between within-class impact and random anchors from support evidence.

The score is the gain in log probability of true labels from narrow versus
broad rank windows, reduced by two estimated standard errors. It is fitted
on the visible support only, before selecting the K anchors. A second guard
checks whether selected labels still point in the same aggregate direction
in linear feature space. No calibration or prediction labels enter either test.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from ._anchor_floor import class_floor
from ._anchor_memory import _complement
from ._anchor_order import ConditionalOrder, reserve
from ._anchor_selection import SELECTORS, select_anchors, support_bank
from ._axis_regions import column_scale_gain


GUIDED = ("guard", "guided", "weak", "strong")
RULES = (*SELECTORS, *GUIDED)


# ---- Retain at least the sign of class-conditional contrasts
def _covariance(x: Tensor, y: Tensor, classes: int) -> Tensor:
    labels = F.one_hot(y.long(), classes).float()
    return (x.T @ (labels - labels.mean(0))) / len(x)


def contrast_ratio(x: Tensor, y: Tensor, classes: int, keep: Tensor) -> Tensor:
    """Projection of the observed class differences onto the original direction."""
    reference = _covariance(x, y, classes)
    chosen = _covariance(x[keep], y[keep], classes)
    return (reference * chosen).sum() / reference.square().sum().clamp_min(1e-9)


@dataclass
class AnchorPlan:
    """One support-only policy, including the global statistic available for retrieval."""

    ids: Tensor
    probes: Tensor
    order: ConditionalOrder | None
    effective: str
    projection: float | None

    @classmethod
    @torch.no_grad()
    def build(
        cls, x: Tensor, y: Tensor, classes: int, k: int, seed: int, limit: int, rule: str,
        min_class_rows: int = 0,
    ) -> AnchorPlan:
        """Use a prespecified local-evidence threshold and a sign preservation guard."""
        if rule not in RULES:
            raise ValueError("Unknown guided anchor policy")
        labels = y
        probes = reserve(len(y), k, seed, limit, y.device)
        v = _complement(probes[None], len(y))[0]
        x, y = x[v], y[v].long()
        order = None
        effective = rule
        if rule in GUIDED:
            effective = "impact" if rule == "guard" else "sample"
            if len(v) >= 128 and rule != "guard":
                first = int(column_scale_gain(x, y, classes, seed)[1].argmax())
                order = ConditionalOrder.fit(x, y, classes, seed, first)
                # Compare factors of 1.01, 1.05 and 1.10 in geometric predictive probability.
                cutoff = {"weak": .01, "guided": .05, "strong": .10}[rule]
                if order.detail > math.log1p(cutoff):
                    effective = "impact"
        # Stratified draws use the labels only. Avoid fitting a metric that
        # will not be used either by the draw or by the contrast guard.
        bank = x if effective == "sample" else support_bank(x, y, classes, seed).bank
        ids = select_anchors(bank, y, classes, k, seed, effective)
        projection = None
        if rule in GUIDED and effective == "impact":
            projection = float(contrast_ratio(bank, y, classes, ids))
            if projection <= 0:
                effective = "sample"
                ids = select_anchors(bank, y, classes, k, seed, effective)
        selected = v[ids]
        if min_class_rows:
            selected = class_floor(labels, selected, probes, classes, seed, min_class_rows)
        return cls(selected, probes, order, effective, projection)
