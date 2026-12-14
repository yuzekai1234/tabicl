"""Bounded task-dependent update in the shallow reader's class coordinates.

Each input is learned on the support set. The projection, centering and
vote statistics are fixed before any query is seen. The same function acts
on real supports and independent queries; its zero initialization exactly
recovers the fixed half-strength intervention.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from tabicl._model._anchor_posterior import Pullback


# ---- Input features
@dataclass
class Evidence:
    """The deployed posterior geometry, with optional padding across synthetic tasks."""

    observed: Tensor
    predicted: Tensor
    write: Tensor
    features: Tensor

    @classmethod
    @torch.no_grad()
    def prepare(
        cls,
        scores: Tensor,
        predicted: Tensor,
        write: Tensor,
        local: Tensor,
        counts: Tensor,
        size: Tensor,
    ) -> Evidence:
        """Use K labels only for the shared reliability estimate, never query labels."""
        if (scores.ndim != 3 or scores.shape != predicted.shape or write.ndim != 3 or local.ndim != 2
                or local.size(0) != len(scores) or not 0 < local.size(1) <= scores.size(1)
                or counts.shape != scores.shape[::2] or counts.shape != write.shape[:2]
                or size.shape != (len(scores),)):
            raise ValueError("Expected padded posterior features and the active label prefix")
        k, c = local.size(1), scores.size(2)
        with torch.autocast(scores.device.type, enabled=False):
            scores, predicted = scores.float(), predicted.float()
            valid = (torch.arange(c, device=scores.device) < size[:, None])[:, None]
            observed = (scores - scores[:, :k].mean(1, keepdim=True)) * valid
            predicted = predicted * valid
            active = F.one_hot(local.long(), c).float().sum(1, keepdim=True)
            total = counts.float()[:, None]
            omitted = total - active
            # Balance the estimates of reliability when the selector raises
            # the minimum number of supports from a low-frequency class.
            importance = (total + 1.) / (active + 1.)
            offset = ((total + 1.) / (omitted + 1.)).log()
            adjusted = (scores + offset).masked_fill(~valid, -1e4)
            logp = adjusted.log_softmax(2)
            prob = logp.exp()
            pi = (total + 1.) / (total.sum(-1, keepdim=True) + size[:, None, None])
            target = local.long().unsqueeze(2)
            weight = importance.expand(-1, k, -1).gather(2, target)
            gain = (logp[:, :k] - pi.log()).gather(2, target)
            average = (weight * gain).sum(1, keepdim=True) / weight.sum(1, keepdim=True)
            uncertainty = -(prob * logp).sum(2, keepdim=True)
            residual = observed - predicted

            def rms(x: Tensor) -> Tensor:
                return (x.square().sum(-1, keepdim=True) / size[:, None, None]).sqrt()

            values = (
                observed / 3., predicted / 3., residual / 3., logp / 4., prob, pi.log() / 4.,
                ((active + 1.) / (total + 1.)).log() / 2., uncertainty, prob.amax(2, keepdim=True),
                rms(observed) / 2., rms(predicted) / 2., rms(residual) / 2., average,
                average - gain.mean(1, keepdim=True), k / total.sum(-1, keepdim=True),
            )
            features = torch.stack([v.expand_as(scores) for v in values], -1).clamp(-5., 5.)
            return cls(observed, predicted, write.float(), features * valid[..., None])

    @classmethod
    @torch.no_grad()
    def from_table(cls, h: Tensor, scores: Tensor, labels: Tensor, counts: Tensor) -> Evidence:
        """Create features on a real, unpadded table with the same active/query order."""
        k = len(labels)
        mapping = Pullback.fit(h[:k], scores[:k])
        pred = (h.float() - mapping.center) @ mapping.read
        return cls.prepare(
            scores[None], pred[None], mapping.write[None], labels[None], counts[None],
            labels.new_tensor([len(counts)], dtype=torch.long),
        )


# ---- A class-equivariant perturbation with no extra deep rows
class PosteriorGate(nn.Module):
    """Bound a learned update around the analytically fitted write.

    Parameters
    ----------
    width : int, default=48
        Number of hidden units per evidence channel.
    limit : float, default=0.5
        Maximum change in either coefficient from its initial value 0.5.
    """

    def __init__(self, width: int = 48, limit: float = .5):
        super().__init__()
        if width < 1 or not 0 < limit <= .5:
            raise ValueError("Expected nonnegative gains bounded by one")
        self.config = dict(width=width, limit=limit)
        self.limit = limit
        self.layers = nn.Sequential(
            nn.Linear(15, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2),
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def coefficients(self, evidence: Evidence) -> Tensor:
        """All tasks, rows and classes share one pointwise gating function."""
        with torch.autocast(evidence.features.device.type, enabled=False):
            return .5 + self.limit * self.layers(evidence.features).tanh()

    def forward(self, evidence: Evidence) -> Tensor:
        """Return the hidden-width displacement without touching the true label embedding."""
        with torch.autocast(evidence.features.device.type, enabled=False):
            a, b = self.coefficients(evidence).unbind(-1)
            return (a * evidence.observed - b * evidence.predicted) @ evidence.write
