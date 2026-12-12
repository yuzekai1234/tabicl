"""Use shallow evidence from support rows that did not receive deep attention.

Each eligible support row is in at most one context. Compare its local
kernel mass to the share of expert predictions that can actually see it.
All weights depend on one query and a fixed support set only.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


# ---- Visibility-weighted correction
@dataclass
class Visibility:
    """Three class-valued measures from the same full-table neighbor search.

    full is normalized. kept drops support rows that did not enter the
    deep contexts. visible further downweights rows seen by only some
    of the participating experts. Neither subset is renormalized.
    """

    full: Tensor
    kept: Tensor
    visible: Tensor

    @classmethod
    @torch.no_grad()
    def from_neighbors(
        cls,
        neighbors: Tensor,
        labels: Tensor,
        classes: int,
        contexts: Tensor,
        mass: Tensor,
        power: float = 1.,
    ) -> Visibility:
        """Compute query-specific mass by label, with the original rank normalization."""
        if (neighbors.ndim != 2 or min(neighbors.shape) < 1 or contexts.ndim != 2 or classes < 2 or power < 0
                or mass.shape != (len(neighbors), len(contexts)) or contexts.numel() > len(labels)):
            raise ValueError("Expected disjoint contexts, neighbors and one mass per query and context")
        assignment = torch.full((len(labels),), len(contexts), device=labels.device, dtype=torch.long)
        assignment[contexts] = torch.arange(len(contexts), device=labels.device)[:, None]
        active = assignment[neighbors]
        credit = torch.cat((mass, mass.new_zeros(len(mass), 1)), dim=1).gather(1, active)
        rank = torch.arange(1, neighbors.size(1) + 1, device=labels.device).float().pow(-power)
        rank = (rank / rank.sum()).expand_as(credit)
        target = labels[neighbors].long()

        def histogram(values: Tensor) -> Tensor:
            return values.new_zeros(len(values), classes).scatter_add_(1, target, values)

        return cls(histogram(rank), histogram(rank * (active < len(contexts))), histogram(rank * credit))

    def correction(self, scores: Tensor, rule: str, strength: float) -> Tensor:
        """Correct temperature-scaled logits using full or unrepresented evidence.

        The prior for each local posterior is one unit of probability
        mass from the model. Log-ratios are defined up to a query-specific
        constant removed by the final softmax.
        """
        if scores.shape != self.full.shape or strength < 0:
            raise ValueError("Expected per-class scores and nonnegative strength")
        p = scores.softmax(1)
        if rule in ("add", "omitted", "unseen"):
            excluded = {"add": self.full, "omitted": self.full - self.kept, "unseen": self.full - self.visible}
            delta = excluded[rule]
            return scores + strength * (delta - delta.sum(1, keepdim=True) * p)
        if rule in ("log", "dropped_log", "unseen_log"):
            reference = {"log": 0., "dropped_log": self.kept, "unseen_log": self.visible}[rule]
            ratio = (self.full + p).clamp_min(1e-12).log() - (reference + p).clamp_min(1e-12).log()
            return scores + strength * ratio
        if rule == "pool":
            flat = (self.full + 1. / (32 * p.size(1))) / (1 + 1. / 32)
            return scores.lerp(flat.log(), strength)
        raise ValueError("Unknown correction")
