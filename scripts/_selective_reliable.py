"""Estimate incremental reliability of a read on nested support folds.

Use via study_selective_reliability.py. K is split in half. For each receiving
half, estimate two gains on labels in the other half. A second split hides
all audit votes before building either the calibration or the hidden proxy.
For queries, use the two population-normalized audits. No neural likelihood
probe, test label or test-batch statistic enters the policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor
from torch.nn import functional as F

from _selective_signal import _strength
from _selective_transfer_gate import _importance
from tabicl._model._anchor_fold import FoldReadout


# ---- Weighted reduction in Brier score, relative to baseline residual energy
def _estimate(truth: Tensor, innovation: Tensor, weight: Tensor) -> Tensor:
    before = truth.square().sum(1)
    amount = (innovation * (2. * truth - innovation)).sum(1)
    scale = (weight * before).sum().clamp_min(1.e-7)
    gain = (weight * amount).sum() / scale
    # Standard error heuristic for a ratio; not an independence guarantee.
    error = (weight * (amount - gain * before)).square().sum().sqrt() / scale
    return torch.stack((gain, error, scale))


def _audit(
    h: Tensor, y: Tensor, prob: Tensor, population: Tensor, fit: Tensor, check: Tensor,
) -> Tensor:
    """Compare two equal-dimensional predictors on the same protected rows."""
    if (len(h) != len(y) or h.ndim != 2 or prob.shape != (len(y), len(population))
            or not len(fit) or not len(check)):
        raise ValueError("Need a fit and an audit sample")
    tally = _importance(y[fit], population)[:, None]
    weight = _importance(y[check], population)
    target = torch.cat((F.one_hot(y.long(), len(population)).float(), prob.float()), 1)
    mean = (tally * target[fit]).sum(0)
    center = (tally * h[fit]).sum(0)
    x = h[fit] - center
    xt = (x * tally).T
    gram = xt @ x
    gram.diagonal().add_(gram.diagonal().mean().clamp_min(1.e-7))
    w = torch.linalg.solve_ex(gram, xt @ (target[fit] - mean)).result
    raw = target[check] - mean
    cond = raw - (h[check] - center) @ w
    return torch.stack([_estimate(*a.chunk(2, dim=1), weight) for a in (raw, cond)])


@dataclass
class Credit:
    """Marginal and conditional reduction for each recipient and the shared query."""

    stats: Tensor

    @classmethod
    @torch.no_grad()
    def estimate(
        cls,
        order: Tensor,
        h: Tensor,
        labels: Tensor,
        u_count: Tensor,
        design: Callable[[Tensor], Tensor],
    ) -> Credit:
        """Fit optional shared scores on the non-receiving quarter only."""
        k = len(order)
        if h.ndim != 2 or len(h) != k or order.shape != labels.shape or k < 8:
            raise ValueError("K supported states and a two-level split required")
        audits = []
        left, right = order.tensor_split(2)
        for held, source in ((left, right), (right, left)):
            fit, check = source.tensor_split(2)
            # The full mask is also applied on the fitting examples. A
            # K vote in check or held cannot reach the scoring coefficients.
            terms = design(torch.cat((held, check)))
            reader = FoldReadout.fit(terms[fit], labels[fit], u_count, k)
            scores = reader.apply(terms[source])
            pop = u_count.float() + torch.bincount(labels[fit].long(), minlength=len(u_count)) * (k / len(fit))
            t, a = torch.arange(len(source), device=h.device).tensor_split(2)
            audits.append(_audit(h[source].float(), labels[source], scores.softmax(1), pop, t, a))
        x = torch.stack(audits)
        # The query policy uses both disjoint audits. Err conservatively
        # and keep the average standard error instead of dividing by sqrt(2).
        return cls(torch.cat((x, x.mean(0, keepdim=True)), 0))

    def details(self) -> dict:
        """Retain the two fold estimates as well as the query decision."""
        return {f"gain_{name}_{col}_{i}": float(self.stats[i, j, k])
                for i in range(3) for j, name in enumerate(("marginal", "partial"))
                for k, col in enumerate(("value", "se", "base"))}

    def weights(self, rule: str) -> tuple[Tensor, Tensor]:
        """Return three write multipliers and the single late multiplier."""
        marginal, partial = self.stats.unbind(1)
        one = torch.ones_like(partial[:, 0])
        low = partial[:, 0] - 2. * partial[:, 1]
        floor = marginal[:, 0] - 2. * marginal[:, 1]
        # These constants are fixed exploratory operating points, not
        # empirical confidence limits or tuned per-source parameters.
        active = low.clamp_min(0.) / (low.clamp_min(0.) + .025)
        late = (floor[2] / .10).clamp(0., 1.)
        if rule == "guard":
            return active, late
        if rule == "hard":
            return (low > 0.).float(), (floor[2] > 0.).float()
        if rule == "trust":
            return active, one[2]
        if rule == "vote":
            return one * 0., late
        if rule == "soft":
            return active.sqrt(), late.sqrt()
        if rule == "stop":
            return one * 0., (low[2] / .05).clamp(0., 1.)
        if rule == "joint":
            return active, active[2]
        if rule == "safe":
            # Preserve only evidence whose extra label prediction is
            # substantial. A weak read can leave both channels untouched.
            return (low / .10).clamp(0., 1.), (low[2] / .05).clamp(0., 1.)
        if rule == "limit":
            # If H explains almost all of Y, a large marginal signal alone
            # is insufficient. Compare the innovation to *total* label variance.
            absolute = (low * partial[:, 2] / marginal[:, 2]).clamp_min(0.)
            return (absolute / .08).clamp_max(1.), late
        raise ValueError("Unknown trust policy")


POLICIES = ("guard", "hard", "trust", "vote", "soft", "stop", "joint", "safe", "limit")


def _diagnostics(scores: Tensor, y: Tensor, count: Tensor) -> dict:
    """Describe out-of-fold predictions using only protected support labels."""
    if scores.shape != (len(y), len(count)):
        raise ValueError("Only K cross-fitted scores expected")
    mass = torch.bincount(y.long(), minlength=len(count))
    population = count + mass
    weights = _importance(y, population)
    prior = (population + 1.) / (population.sum() + len(count))
    fitprior = (mass + 1.) / (mass.sum() + len(count))
    loss = -scores.log_softmax(1).gather(1, y.long()[:, None]).flatten()
    prob = scores.softmax(1)
    hot = F.one_hot(y.long(), len(count)).float()
    brier = (weights * (prob - hot).square().sum(1)).sum()
    details = dict(oof_ll=(weights * loss).sum(), oof_brier=brier, oof_strength=_strength(scores),
                   oof_ref_ll=-(prior * prior.log()).sum(),
                   prior_tv=.5 * (prior - fitprior).abs().sum(), prior_peak=(prior / fitprior).log().abs().amax())
    values = torch.stack(list(details.values())).tolist()
    return dict(zip(details, values))
