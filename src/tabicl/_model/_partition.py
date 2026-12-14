"""Route a *single* feature and label view through multiple support contexts.

The table is normalized once and the backbone is shared. For G contexts
of K rows, total support states per layer are G*K. Sparse query routing
can also avoid evaluating every query in every context. This module does
not alter the pretrained Transformer or its column and row encoders.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ._balanced_context import exchange_rows
from ._compact import CompactCache, compact_logits
from ._regions import Regions
from .inference_config import InferenceConfig
from .tabicl import TabICL


# ---- Routing rules
def route_mass(weights: Tensor, policy: str) -> Tensor:
    """Select the most relevant contexts independently for each query and renormalize."""
    if weights.ndim != 2 or not weights.size(1):
        raise ValueError("Expected a matrix of per-context responsibilities")
    if policy == "soft":
        return weights
    if policy == "uniform":
        return torch.full_like(weights, 1 / weights.size(1))
    values, order = weights.sort(dim=1, descending=True, stable=True)
    if policy in ("hard", "top2"):
        size = 1 if policy == "hard" else 2
        values[:, size:] = 0
    elif policy == "mass90":
        # Keep the shortest prefix with at least 90% of the mass.
        values = values.masked_fill((values.cumsum(1) - values) >= 0.9, 0)
    else:
        raise ValueError("Unknown query routing policy")
    sparse = torch.zeros_like(weights).scatter_(1, order, values)
    return sparse / sparse.sum(1, keepdim=True).clamp_min(1e-9)


@dataclass
class Partition:
    """Support-only index and contexts for a single preprocessing view."""

    layout: Regions
    ids: Tensor

    @classmethod
    def fit(cls, x: Tensor, labels: Tensor, classes: int, groups: int, k: int, seed: int, rule: str) -> Partition:
        """Allocate G fixed contexts. Count all G*K deep support evaluations, including repeats."""
        layout = Regions.fit(x, labels.long(), classes, groups, groups, seed, learned=False)
        if rule == "plain":
            ids = layout.select(k)
        elif rule in ("cover", "exchange"):
            ids = exchange_rows(layout, k, 0.125 if rule == "exchange" else 0.)
        else:
            raise ValueError("Unknown context allocation")
        return cls(layout, ids)

    @property
    def storage_bytes(self) -> int:
        """Return the size of the persistent full support index and context indices."""
        entries = [self.ids, self.layout.owner, *vars(self.layout.index).values()]
        if hasattr(self.layout, "ordered"):
            entries.append(self.layout.ordered)
            entries.append(getattr(self.layout, "rank", None))
        return sum(a.untyped_storage().nbytes() for a in entries if isinstance(a, Tensor))

    @torch.no_grad()
    def candidates(
        self, model: TabICL, x: Tensor, y: Tensor, config: InferenceConfig, classes: int,
    ) -> Tensor:
        """Materialize all outputs for quality ablation, never used for sparse timing."""
        out = [compact_logits(model, x, y, config, classes, ids, False) for ids in self.ids]
        return torch.stack(out, dim=1)

    @torch.no_grad()
    def prefill(
        self, model: TabICL, x: Tensor, y: Tensor, config: InferenceConfig, classes: int,
    ) -> list[CompactCache]:
        """Keep one K-row column and deep cache per context, without storing new queries."""
        return [CompactCache.prefill(model, x, y, config, classes, ids, False) for ids in self.ids]

    @torch.no_grad()
    def predict(
        self,
        model: TabICL,
        query: Tensor,
        config: InferenceConfig,
        classes: int,
        policy: str,
        support: Tensor | None = None,
        labels: Tensor | None = None,
        caches: list[CompactCache] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Only run nonzero query-context pairs and skip unused contexts on the cold path."""
        if caches is None:
            if support is None or labels is None or len(labels) != len(self.layout.owner) or len(support) != len(labels):
                raise ValueError("Missing support rows or labels")
        elif len(caches) != len(self.ids) or support is not None or labels is not None:
            raise ValueError("Provide one cache per context OR the original supports")
        weights = route_mass(self.layout.weights(query), policy)
        logits = weights.new_zeros(len(query), classes)
        for i, ids in enumerate(self.ids):
            live = torch.where(weights[:, i] > 0)[0]
            if not live.numel():
                continue
            batch = query[live]
            if caches is None:
                inputs = torch.cat((support, batch))
                out = compact_logits(model, inputs, labels, config, classes, ids, False)
            else:
                out = caches[i].logits(model, batch, config)
            logits[live] += weights[live, i, None] * out
        return logits, weights
