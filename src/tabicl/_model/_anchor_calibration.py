"""Calibrate full-memory evidence on a small, disjoint subset of omitted rows.

A single K-support transformer call predicts calibration rows and production
queries together. Calibration rows never supply deep keys. The shallow bank
uses no calibration labels for its geometry, choosing rank axes or computing
leave-out votes. Only the final small convex fit receives those labels.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from ._anchor_memory import _complement
from ._anchor_metric import SupportMap
from ._axis_regions import column_scale_gain
from ._metric import MetricMemory
from ._rank_memory import _bounds, _local_counts
from ._routed_search import nearest_keys, score_cells


# ---- Support-side calibration fold
def heldout(ids: Tensor, n: int, seed: int, limit: int) -> Tensor:
    """Randomly sample omitted support indices, independently of all prediction rows."""
    if ids.ndim != 1 or limit < 1 or not 0 < len(ids) < n:
        raise ValueError("Calibration requires at least one omitted support")
    other = _complement(ids[None], n)[0]
    gen = torch.Generator(device=ids.device).manual_seed(seed + 1)
    return other[torch.randperm(len(other), generator=gen, device=ids.device)[:min(limit, max(1, len(other) // 3))]]


def _log(p: Tensor) -> Tensor:
    return p.clamp_min(1e-9).log()


def _center(scores: Tensor) -> Tensor:
    """Remove softmax-invariant constants before fitting the readout."""
    return scores - scores.mean(-1, keepdim=True)


def _basis(score: Tensor, tally: Tensor, kept: Tensor, scale: int) -> dict[str, Tensor]:
    """Use both the marginal evidence and its increment over active rows."""
    c = score.size(1)
    prior = score.softmax(1)
    # Same 1-unit prior in both measures. Normalization cancels in softmax.
    complete = _log(tally + 1. / c)
    residual = _log(tally + prior + .25 / c) - _log(kept + prior + .25 / c)
    novel = tally - kept
    return {
        f"pool{scale}": _center(complete),
        f"delta{scale}": _center(residual),
        f"new{scale}": _center(_log(novel.clamp_min(0.) + 1. / c)),
    }


def neighborhood_terms(
    score: Tensor, labels: Tensor, ids: Tensor, neighbors: Tensor,
    scales: tuple[int, ...] = (1, 4, 16, 64),
) -> dict[str, Tensor]:
    """Compute a full, a missing and a matched difference signal per rank scale."""
    if len(score) != len(neighbors) or not len(scales) or min(scales) < 1:
        raise ValueError("Mismatched local evidence")
    active = torch.zeros(len(labels), device=labels.device, dtype=torch.bool)
    active[ids] = True
    result = {}
    # Keep temporary tensors proportional to Q times the number of classes.
    full = score.new_zeros(score.shape)
    kept = torch.zeros_like(full)
    start = 0
    for scale in scales:
        close = neighbors[:, start:scale]
        y = labels[close].long()
        full.scatter_add_(1, y, torch.ones_like(y, dtype=full.dtype))
        kept.scatter_add_(1, y, active[close].to(full.dtype))
        result.update(_basis(score, full, kept, scale))
        start = scale
    return result


def _rank_terms(
    bank: Tensor, labels: Tensor, query: Tensor, classes: int, column: int,
) -> dict[str, Tensor]:
    """Tie-aware evidence at several scales on one support-selected continuous axis."""
    values, order = bank[:, column].reshape(1, -1).contiguous().sort()
    left, right = _bounds(values, query[:, column:column + 1])
    onehot = F.one_hot(labels[order].long(), classes)
    prefix = F.pad(onehot.cumsum(1, dtype=torch.float32), (0, 0, 1, 0))
    result = {}
    for width in (2, 8, 32, 128):
        counts, _ = _local_counts(values, prefix, left, right, width)
        result[f"axis{width}"] = _center(_log(counts[0] + 1. / classes))
    return result


# ---- Regularized multinomial stacking
def _stack(design: dict[str, Tensor], names: tuple[str, ...]) -> Tensor:
    return torch.stack([design[key] for key in names], dim=-1)


@torch.no_grad()
def _solve(
    x: Tensor,
    y: Tensor,
    penalty: float = 24.,
    steps: int = 6,
) -> Tensor:
    """Fit shared class-equivariant coefficients with a prior on the initial prediction.

    The objective is the sum of multinomial log losses plus half the ridge
    penalty times squared distance from the unmodified model. The parameter
    count does not depend on the number or ordering of classes.
    """
    if (x.ndim != 3 or x.size(0) != y.numel() or min(x.shape) <= 0 or penalty <= 0 or steps < 1):
        raise ValueError("Expected nonempty calibration data and positive regularization")
    n, c, p = x.shape
    target = F.one_hot(y.long(), c).float()
    base = x.new_zeros(p)
    base[0] = 1.
    eye = torch.eye(p, device=x.device, dtype=x.dtype)
    w = base.clone()
    for _ in range(steps):
        scores = x @ w
        prob = scores.softmax(1)
        grad = ((prob - target)[..., None] * x).sum((0, 1)) + penalty * (w - base)
        centered = x - (prob[..., None] * x).sum(1, keepdim=True)
        hessian = centered.flatten(0, 1).T @ (centered * prob[..., None]).flatten(0, 1) + penalty * eye
        update = torch.linalg.solve_ex(hessian, grad).result
        # A short batched line search, including the previous iterate.
        options = w[:, None] - update[:, None] * x.new_tensor([1., .5, .25, .125, 0.])
        logp = (x @ options).log_softmax(1)
        losses = -(target[..., None] * logp).sum((0, 1))
        losses += .5 * penalty * (options - base[:, None]).square().sum(0)
        w = options.index_select(1, losses.argmin().reshape(1)).flatten()
    return w


@dataclass
class Calibration:
    """A tiny task-specific logit readout. No cross-query statistics are used."""

    names: tuple[str, ...]
    weights: Tensor

    @classmethod
    def fit(
        cls, terms: dict[str, Tensor], target: Tensor, prefixes: tuple[str, ...], penalty: float = 24.,
    ) -> Calibration:
        """Estimate coefficients using the held-out prefix only."""
        if not len(target) or not prefixes:
            raise ValueError("Expected calibration probes and evidence terms")
        names = ("deep", *(k for k in terms if k != "deep" and k.startswith(prefixes)))
        x = _stack({k: v[:len(target)] for k, v in terms.items()}, names)
        return cls(names, _solve(x, target, penalty))

    def apply(self, terms: dict[str, Tensor]) -> Tensor:
        """Apply the same small linear map independently to each score vector."""
        return _stack(terms, self.names) @ self.weights


# ---- Geometry chosen without production queries
@dataclass
class RetrievalCalibration:
    """Training-only geometry for two local kernels and a support-selected axis."""

    memory: MetricMemory
    visible: Tensor
    column: int | None
    ids: Tensor
    x: Tensor
    y: Tensor
    mapping: SupportMap | None = None

    @classmethod
    @torch.no_grad()
    def fit(
        cls,
        x: Tensor,
        y: Tensor,
        classes: int,
        ids: Tensor,
        probes: Tensor,
        seed: int,
        adapt: int,
        use_axis: bool,
        representation: str = "linear",
    ) -> RetrievalCalibration:
        """Fit statistics on supports outside the calibration fold."""
        if (x.ndim != 2 or y.shape != (len(x),) or probes.ndim != 1 or ids.ndim != 1 or not len(probes)
                or torch.cat((ids, probes)).unique().numel() != len(ids) + len(probes)):
            raise ValueError("Expected separate calibration and active support rows")
        visible = _complement(probes[None], len(x))[0]
        bank = x[visible]
        mapping = None
        if representation != "linear":
            mapping = SupportMap.fit(bank, representation)
            bank = mapping.apply(bank)
        memory = MetricMemory.fit(bank, y[visible], classes, seed, steps=adapt)
        column = None
        if use_axis and len(visible) >= 128:
            _, gain = column_scale_gain(x[visible], y[visible], classes, seed)
            column = int(gain.argmax())
        return cls(memory, visible, column, ids, x, y, mapping)

    def normalize(self, x: Tensor) -> Tensor:
        """Map a batch into the support-fitted metric, leaving axis lookups unmodified."""
        raw = x if self.mapping is None else self.mapping.apply(x)
        return ((raw.float() - self.memory.mean) / self.memory.scale).clamp(-6, 6)

    @torch.no_grad()
    def terms(self, query: Tensor, score: Tensor, calibration: bool = False) -> dict[str, Tensor]:
        """Use all training labels for deployment and the visible bank for fitting."""
        keys = self.memory
        query = query.float()
        if len(score) != len(query) or score.size(1) != keys.classes:
            raise ValueError("Expected one score per query and training class")
        z = self.normalize(query)
        bank = keys.bank if calibration else self.normalize(self.x)
        near = nearest_keys(bank, z, 64, score_cells(bank), precision=keys.precision)
        if calibration:
            near = self.visible[near]
        result = {"deep": _center(score.float())}
        result.update(neighborhood_terms(score.float(), self.y, self.ids, near))
        if self.column is not None:
            x = self.x[self.visible] if calibration else self.x
            y = self.y[self.visible] if calibration else self.y
            result.update(_rank_terms(x, y, query, keys.classes, self.column))
        return result
