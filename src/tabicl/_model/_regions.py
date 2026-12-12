"""Share local support regions across ensemble views at a hard per-view budget.

A query can put more weight on views containing a nearby part of the table.
The views and all K-row support sets are fixed before receiving any queries.
Unlike running several independent pages *per* estimator, there is just one
deep context per view, even if the query batch spans the entire table.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from ._active import cyclic_indices
from ._compact import compact_logits
from ._metric import MetricMemory, fit_index
from ._pages import _bisect
from ._reader import ResidualReader
from ._selective import RowMemory, read_context
from .inference_config import InferenceConfig
from .tabicl import TabICL


# ---- Support-only layout
def _draw(pool: Tensor, y: Tensor, k: int, seed: int, view: int) -> Tensor:
    if k == 0:
        return pool[:0]
    if k == len(pool):
        return pool
    return pool[cyclic_indices(y[pool], k, seed, view)]


@dataclass
class Regions:
    """One table geometry, with distinct fixed local contexts across views."""

    index: MetricMemory
    owner: Tensor
    groups: int
    views: int
    seed: int

    @classmethod
    @torch.no_grad()
    def fit(
        cls, x: Tensor, labels: Tensor, classes: int, groups: int, views: int, seed: int, learned: bool = True,
    ) -> Regions:
        """Partition the first support view at median splits in a shared feature geometry."""
        if (groups < 1 or groups > min(len(x), views) or groups & (groups - 1)
                or views % groups or len(labels) != len(x)):
            raise ValueError("Choose a power-of-two group count dividing the number of views")
        index = MetricMemory.fit(x, labels, classes, seed, steps=16 if learned else 0)
        keys = index.bank * index.precision.sqrt()
        order = _bisect(keys, int(math.log2(groups)), seed)
        cuts = torch.arange(groups + 1, device=x.device) * len(x) // groups
        owner = torch.empty_like(order)
        owner[order] = torch.bucketize(torch.arange(len(x), device=x.device), cuts[1:-1], right=True)
        return cls(index, owner, groups, views, seed)

    def select(self, k: int, reserve: float = 0.125) -> Tensor:
        """Take local rows first and fill remaining slots from other regions by class."""
        n = len(self.owner)
        if not 0 < k <= n or not 0 <= reserve < 1:
            raise ValueError("Expected a valid budget and a global fraction in [0,1)")
        ids = torch.arange(n, device=self.owner.device)
        result = []
        for view in range(self.views):
            region, replica = view % self.groups, view // self.groups
            inside = self.owner == region
            pool, rest = ids[inside], ids[~inside]
            local_count = max(k - len(rest), min(len(pool), k - int(reserve * k)))
            local = _draw(pool, self.index.labels, local_count, self.seed + region, replica)
            global_ids = _draw(rest, self.index.labels, k - local_count, self.seed + self.groups + region, replica)
            result.append(torch.cat((local, global_ids)).sort().values)
        return torch.stack(result)

    @torch.no_grad()
    def weights(
        self, queries: Tensor, neighbors: int = 32, uniform: float = 0.125, membership: Tensor | None = None,
    ) -> Tensor:
        """Translate nearby support memberships to view weights for each individual query.

        Give each support a reciprocal-rank vote. Ensemble replicas of a
        region receive equal shares of its mass. A small uniform component
        preserves the other views when a query lies on a sharp boundary.
        If membership is provided, its rows describe fractional assignment
        to individual views instead of the original partition ownership.
        """
        if not 0 <= uniform <= 1 or neighbors < 1 or not len(queries):
            raise ValueError("Expected a nonempty query set and valid neighbor weights")
        if membership is not None and membership.shape != (len(self.owner), self.views):
            raise ValueError("Membership must map every support row to all views")
        with torch.autocast(queries.device.type, enabled=False):
            index = self.index
            z = ((queries.float() - index.mean) / index.scale).clamp(-6, 6)
            weighted = index.bank * index.precision
            norm = (weighted * index.bank).sum(1)
            count = min(neighbors, len(self.owner))
            importance = torch.arange(1, count + 1, device=z.device).float().reciprocal()
            importance = importance / importance.sum()
            chunks = []
            for part in z.split(max(1, (1 << 22) // len(self.owner))):
                score = torch.addmm(-norm, part, weighted.T, alpha=2)
                near = score.topk(count, dim=1).indices
                if membership is None:
                    members = F.one_hot(self.owner[near], self.groups).float()
                else:
                    members = membership[near]
                mass = (members * importance[None, :, None]).sum(1)
                rep = self.views // self.groups if membership is None else 1
                chunks.append((1 - uniform) * mass.repeat(1, rep) / rep + uniform / self.views)
            return torch.cat(chunks)


# ---- One view, one context
@torch.no_grad()
def region_logits(
    model: TabICL,
    memory: RowMemory | None,
    reader: ResidualReader | None,
    x: Tensor,
    y: Tensor,
    ids: Tensor,
    config: InferenceConfig,
    classes: int,
    base: str,
    pool: bool,
    seed: int,
    view: int,
) -> Tensor:
    """Compute the unweighted logits of a region. Route only after class unshuffling."""
    if base == "compact":
        out = compact_logits(model, x, y, config, classes, ids, False)
    elif base in ("encoded", "reader") and memory is not None:
        predictor = model.icl_predictor
        with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
            if base == "encoded":
                out = read_context(predictor, memory.support[ids][None], memory.query[None], classes)[0]
            elif reader is not None:
                out = reader(
                    predictor, memory.support[None], memory.keys[None], memory.query[None], ids[None], raw=x[None],
                )[0, :, :classes]
            else:
                raise ValueError("A reader is required for this regional prediction")
    else:
        raise ValueError("Unknown regional base or missing encoded rows")
    if pool:
        index = fit_index(x[:len(y)], y, classes, "nca", seed, view)
        out = index.lookup(x[len(y):]).combine(out, "pool")
    return out
