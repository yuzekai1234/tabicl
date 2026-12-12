"""Estimate the task-specific value of full-memory retrieval from reserved support rows.

A calibration point partially fits its own label. Its optimism is estimated
by one Newton deletion step under the same multinomial ridge objective.
Keeping the full Hessian in this step is a first-order influence approximation,
not exact leave-one-out cross-validation. The confidence test compares paired
losses inside the training split. No external queries or labels are involved.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from ._anchor_calibration import Calibration, _stack


# ---- Influence and empirical utility of the augmented predictor
@dataclass
class DeletionRisk:
    """Fitted linear readout, first-order leave-out losses and optimism correction."""

    fit: Calibration
    losses: Tensor
    optimism: Tensor

    @classmethod
    @torch.no_grad()
    def assess(
        cls, terms: dict[str, Tensor], truth: Tensor, prefixes: tuple[str, ...], penalty: float = 24.,
    ) -> DeletionRisk:
        """Estimate the loss of label i with its direct gradient contribution removed."""
        fit = Calibration.fit(terms, truth, prefixes, penalty)
        x = _stack(terms, fit.names)[:len(truth)].float()
        logits = x @ fit.weights
        prob = logits.softmax(1)
        residual = prob - F.one_hot(truth.long(), prob.size(1))
        # g_i = X_i^T (p_i - y_i). Multiclass Hessian uses the categorical covariance.
        gradient = (x * residual[..., None]).sum(1)
        centered = x - (x * prob[..., None]).sum(1, keepdim=True)
        hessian = centered.flatten(0, 1).T @ (centered * prob[..., None]).flatten(0, 1)
        hessian.diagonal().add_(penalty)
        step = torch.linalg.solve_ex(hessian, gradient.T).result.T
        difference = (x * step[:, None]).sum(2)
        loo = F.cross_entropy(logits + difference, truth.long(), reduction="none")
        return cls(fit, loo, (gradient * step).sum(1))

    def compare(self, base: DeletionRisk) -> tuple[Tensor, Tensor]:
        """Return the mean and standard error of paired predicted improvements."""
        if self.losses.shape != base.losses.shape:
            raise ValueError("The same calibration fold is required")
        sd, mean = torch.std_mean(base.losses - self.losses, correction=0)
        return mean, sd / math.sqrt(len(self.losses))


def interpolate(base: Calibration, added: Calibration, weight: Tensor) -> Calibration:
    """Combine nested feature sets, including the independently estimated deep temperatures."""
    if not set(base.names).issubset(added.names):
        raise ValueError("The base features must be contained in the candidate")
    position = {key: j for j, key in enumerate(base.names)}
    zero = base.weights.new_zeros(())
    mapped = torch.stack([base.weights[position[k]] if k in position else zero for k in added.names])
    return Calibration(added.names, torch.lerp(mapped, added.weights, weight))


def trust_weight(mean: Tensor, stderr: Tensor, policy: str) -> Tensor:
    """Test paired benefit or shrink toward the deep-only solution."""
    if policy == "soft":
        # Continuous shrinkage with no positive reward for a negative estimate.
        return mean.clamp_min(0.) / (mean.clamp_min(0.) + stderr).clamp_min(1e-12)
    if policy in ("any", "one", "two"):
        mult = {"any": 0., "one": 1., "two": 2.}[policy]
        return (mean > mult * stderr).float()
    raise ValueError("Unknown risk policy")


@dataclass
class SupportReadout:
    """Predict with a support-gated memory and keep fit diagnostics for audits."""

    model: Calibration
    gains: Tensor
    errors: Tensor
    optimism: Tensor
    index: int

    @classmethod
    @torch.no_grad()
    def fit(
        cls, terms: dict[str, Tensor], truth: Tensor, groups: tuple[tuple[str, ...], ...],
        penalty: float = 24., multiplier: float = 1.,
    ) -> SupportReadout:
        """Choose the strongest lower bound on the gain over a recalibrated temperature."""
        if not groups or multiplier < 0:
            raise ValueError("Expected candidate groups and nonnegative uncertainty multiplier")
        base = DeletionRisk.assess(terms, truth, ("empty",), penalty)
        fits = [DeletionRisk.assess(terms, truth, group, penalty) for group in groups]
        paired = [entry.compare(base) for entry in (base, *fits)]
        gain, error = torch.stack([torch.stack(u) for u in paired]).T
        chosen = int((gain - multiplier * error).argmax())
        models = [base, *fits]
        optimism = torch.stack([model.optimism.sum() for model in models])
        return cls(models[chosen].fit, gain, error, optimism, chosen)
