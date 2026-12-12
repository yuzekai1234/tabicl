"""Estimate whether a support table contains a dominant local ordering.

Pick an ordering feature on one subset, then measure its held-out predictive
information on a disjoint subset. Every sample can still enter a context at
inference time. No downstream evaluation row is used to build this diagnostic.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from ._axis_regions import column_scale_gain
from ._metric import MetricMemory
from ._rank_memory import _bounds, _local_counts


# ---- Cross-fitted evidence on one support table
@dataclass(frozen=True)
class AxisEvidence:
    """Log-score estimates and paired differences (nats per probe)."""

    column: int
    screen: float
    level: float
    second: float
    axis: float
    multivariate: float
    broad: float
    detail: float
    detail_se: float
    margin: float
    margin_se: float
    incremental: float
    incremental_se: float
    tie_rate: float

    def prefer_order(self, gate: str) -> bool:
        """Require reproducible detail, then check its value against a joint metric."""
        resolved = self.detail > 2 * self.detail_se
        extra = self.incremental > 2 * self.incremental_se
        if gate == "gate_strict":
            return resolved and self.margin > 2 * self.margin_se
        if gate == "gate_extra":
            return resolved and extra
        if gate == "gate_margin":
            return resolved and extra and self.margin > 0
        if gate == "gate_resolved":
            return resolved and extra and self.tie_rate < 0.5
        if gate == "gate_continuous":
            return resolved and extra and self.tie_rate <= 0.05
        raise ValueError("Unknown evidence gate")


def _split(
    n: int,
    seed: int,
    device: torch.device,
    probes: int,
) -> tuple[Tensor, Tensor]:
    """Draw disjoint screening and confirmation data."""
    size = min(n // 4, probes)
    gen = torch.Generator(device=device).manual_seed(seed)
    perm = torch.randperm(n, generator=gen, device=device)
    return perm[size:], perm[:size]


def _multivariate(
    bank: Tensor,
    query: Tensor,
    labels: Tensor,
    targets: Tensor,
    base: Tensor,
    widths: tuple[int, ...],
) -> Tensor:
    """Score true labels in multiscale neighborhoods with a common prior."""
    norm = bank.square().sum(1)
    predictions = []
    for block in query.split(max(1, (1 << 22) // len(bank))):
        scores = torch.addmm(-norm, block, bank.T, alpha=2)
        predictions.append(scores.topk(min(len(bank), max(widths)), dim=1).indices)
    near = torch.cat(predictions)
    matches = (labels[near] == targets[:, None]).cumsum(1, dtype=torch.float32)
    votes = [(matches[:, min(w, len(bank)) - 1] + 4 * base) / (min(w, len(bank)) + 4) for w in widths]
    return torch.stack(votes).mean(0)


@torch.no_grad()
def axis_evidence(
    x: Tensor,
    y: Tensor,
    classes: int,
    seed: int,
    probes: int = 2048,
) -> AxisEvidence:
    """Screen by local vs broad gain, confirm on unused rows and labels.

    The margin compares the proposed one-dimensional ordering with a
    multivariate metric on the same retained examples. Incremental evidence
    compares adding the local distribution to adding the broad distribution,
    each with equal mixture weight alongside the multivariate estimator.
    """
    if x.ndim != 2 or x.size(1) < 1 or len(x) < 128 or y.shape != (len(x),) or classes < 2 or probes < 32:
        raise ValueError("Expected at least 128 support rows and 32 possible probes")
    train, hold = _split(len(x), seed, x.device, probes)
    labels, targets = y[train].long(), y[hold].long()
    widths = (8, 32, 128)
    with torch.autocast(x.device.type, enabled=False):
        level, detail = column_scale_gain(x[train], labels, classes, seed + 1, probes)
        col = int(detail.argmax())
        prior = (torch.bincount(labels, minlength=classes) + 1.) / (len(train) + classes)
        base = prior[targets]
        ordered, order = x[train, col].float().view(1, -1).sort()
        left, right = _bounds(ordered, x[hold, col].float().view(-1, 1))
        prefix = F.pad(F.one_hot(labels[order], classes).cumsum(1, dtype=torch.float32), (0, 0, 1, 0))
        preds = []
        for width in (*widths, max(256, len(train) // 8)):
            counts, total = _local_counts(ordered, prefix, left, right, width)
            correct = counts[0].gather(1, targets[:, None]).squeeze(1)
            preds.append((correct + 4 * base) / (total[0] + 4))
        axis = torch.stack(preds[:-1]).mean(0)
        broad = preds[-1]
        memory = MetricMemory.fit(x[train], labels, classes, seed, steps=0)
        query = ((x[hold].float() - memory.mean) / memory.scale).clamp(-6, 6)
        multi = _multivariate(memory.bank, query, labels, targets, base, widths)
        values = [
            detail[col], level[col], detail.topk(min(2, len(detail))).values[-1],
            (axis.log() - base.log()).mean(), (multi.log() - base.log()).mean(), (broad.log() - base.log()).mean(),
        ]
        for delta in (
            axis.log() - broad.log(),
            axis.log() - multi.log(),
            (multi + axis).log() - (multi + broad).log(),
        ):
            std, mean = torch.std_mean(delta, correction=0)
            values.extend((mean, std / math.sqrt(len(hold))))
        values.append(((right - left) > widths[-1]).float().mean())
        return AxisEvidence(col, *torch.stack(values).tolist())
