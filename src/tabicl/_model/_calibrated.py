"""Calibrate a local readout on disjoint support rows, without deep probes.

A metric fit, scale-selection set and reliability set are disjoint. The
complete index is then rebuilt on every support row with the same estimator
as the uncalibrated control. The full cost includes both metric fits.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from ._metric import MetricMemory


# ---- Support-only calibration
def _partition(n: int, seed: int, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    b = min(1024, n // 8)
    gen = torch.Generator(device=device).manual_seed(seed + 212)
    ids = torch.randperm(n, device=device, generator=gen)
    return ids[2*b:], ids[:b], ids[b:2*b]


def _scale_weights(logp: Tensor, labels: Tensor) -> Tensor:
    """Fit a regularized geometric pool on the simplex using exponentiated gradients."""
    w = logp.new_full((logp.size(1),), 1 / logp.size(1))
    targets = F.one_hot(labels.long(), logp.size(2)).float()
    prior = w.clone()
    for _ in range(16):
        probs = torch.einsum("bsc,s->bc", logp, w).softmax(1)
        grad = torch.einsum("bc,bsc->s", probs - targets, logp) / len(logp)
        grad = grad + 0.04 * (w - prior)
        w = (w.clamp_min(1e-8).log() - 2 * grad).softmax(0)
    return w


def _trust(logits: Tensor, labels: Tensor, prior: Tensor) -> Tensor:
    """Downweight local evidence when its log score is no better than the class prior.

    The multiplier is a heuristic. Take a lower estimate of relative log-loss
    reduction over the class prior and map its square root to [0, 0.5].
    """
    reference = -prior[labels.long()].log()
    gains = reference - F.cross_entropy(logits, labels.long(), reduction="none")
    sigma, gain = torch.std_mean(gains, correction=0)
    ratio = (gain - sigma / math.sqrt(len(gains))) / reference.mean().clamp_min(1e-6)
    return 0.5 * ratio.clamp(0, 1).sqrt()


@dataclass
class CalibratedRead:
    """A multiscale index, geometric-scale weights and an estimated mixing strength."""

    index: MetricMemory
    weights: Tensor
    trust: Tensor

    @classmethod
    @torch.no_grad()
    def fit(cls, x: Tensor, labels: Tensor, classes: int, seed: int) -> CalibratedRead:
        """Estimate scale and strength using independent sets, then rebuild the production index."""
        if len(x) != len(labels) or not len(x):
            raise ValueError("Expected aligned support data")
        with torch.autocast(x.device.type, enabled=False):
            index = MetricMemory.fit(x, labels, classes, seed)
            train, tune, verify = _partition(len(x), seed, x.device)
            if len(tune) < 32:
                return cls(index, x.new_full((4,), 0.25), x.new_zeros(()))
            pilot = MetricMemory.fit(x[train], labels[train], classes, seed)
            scales = pilot.lookup(x[torch.cat((tune, verify))]).complete.log()
            weights = _scale_weights(scales[:len(tune)], labels[tune])
            prior = (torch.bincount(labels[train].long(), minlength=classes).float() + 1) / (len(train) + classes)
            logits = torch.einsum("bsc,s->bc", scales[len(tune):], weights)
            trust = _trust(logits, labels[verify], prior)
            return cls(index, weights, trust)

    def combine(self, logits: Tensor, x: Tensor, mode: str, temperature: float) -> Tensor:
        """Compare a fixed mixture, global trust and a conservative cap, with the same metric."""
        if mode not in ("scales", "trust", "capped") or temperature <= 0:
            raise ValueError("Unknown calibration mode or invalid temperature")
        logp = self.index.lookup(x).complete.log()
        local = torch.einsum("bsc,s->bc", logp, self.weights)
        alpha = self.trust if mode == "trust" else self.trust.clamp_max(0.25)
        if mode == "scales":
            alpha = 0.25
        return (1 - alpha) * logits + temperature * alpha * local
