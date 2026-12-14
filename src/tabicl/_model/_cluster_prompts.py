"""Fixed-size cluster contexts on the same frozen TabICLv2 backbone.

The sampling rule follows MICP, Xu et al., ICLR 2025, section 3.2, Eq. 2
(https://arxiv.org/pdf/2405.16156#page=5). This is a mechanism control:
one preprocessing view per cluster, identical K and total context slots to
the balanced router. No CAPFN adapter or downstream network training.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
import torch
from torch import Tensor
from torch.nn import functional as F

from ._metric import MetricMemory
from ._regions import Regions


# ---- Shared geometry
def _score(x: Tensor, centers: Tensor) -> Tensor:
    """Return negative squared distance, omitting the query norm."""
    return torch.addmm(-centers.square().sum(1), x, centers.T, alpha=2)


def centroid_weights(layout: Regions, queries: Tensor, centers: Tensor | None = None) -> Tensor:
    """Send a query to its closest center with equal mass on replicas."""
    index = layout.index
    with torch.autocast(queries.device.type, enabled=False):
        z = ((queries.float() - index.mean) / index.scale).clamp(-6, 6)
        if centers is None:
            members = F.one_hot(layout.owner, layout.groups).T.float()
            centers = (members @ index.bank) / members.sum(1, keepdim=True).clamp_min(1)
        winner = _score(z, centers).argmax(1)
        replicas = layout.views // layout.groups
        return F.one_hot(winner, layout.groups).float().repeat(1, replicas) / replicas


@dataclass
class ClusterPrompts:
    """K-means regions and one fixed support prompt per center."""

    layout: Regions
    centers: Tensor

    @classmethod
    @torch.no_grad()
    def fit(cls, x: Tensor, labels: Tensor, classes: int, groups: int, seed: int) -> ClusterPrompts:
        """Fit the geometry without consulting the labels or observing any queries."""
        if groups < 1 or groups > len(x):
            raise ValueError("Invalid cluster count")
        index = MetricMemory.fit(x, labels, classes, seed, steps=0)
        z = np.ascontiguousarray(index.bank.cpu().numpy())
        km = KMeans(n_clusters=groups, init="k-means++", n_init=5, max_iter=100, random_state=seed).fit(z)
        centers = torch.as_tensor(km.cluster_centers_, device=x.device)
        owner = torch.as_tensor(km.labels_, device=x.device, dtype=torch.long)
        return cls(Regions(index, owner, groups, groups, seed), centers)

    def select(self, k: int) -> Tensor:
        """Sample a large cluster uniformly, or use K neighbors of a small cluster's center."""
        layout = self.layout
        n = len(layout.owner)
        if not 1 <= k <= n:
            raise ValueError("Invalid prompt size")
        device = layout.owner.device
        gen = torch.Generator(device=device).manual_seed(layout.seed)
        scores = _score(layout.index.bank, self.centers)
        rows = []
        for i in range(layout.groups):
            members = torch.where(layout.owner == i)[0]
            if len(members) >= k:
                order = torch.randperm(len(members), device=device, generator=gen)
                chosen = members[order[:k]]
            else:
                chosen = scores[:, i].argsort(descending=True, stable=True)[:k]
            rows.append(chosen.sort().values)
        return torch.stack(rows)

    def weights(self, queries: Tensor) -> Tensor:
        """Use the exact center-based router for both new and repeated queries."""
        return centroid_weights(self.layout, queries, self.centers)
