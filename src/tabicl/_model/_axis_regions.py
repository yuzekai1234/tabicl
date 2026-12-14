"""Order real support contexts along a column with fine-scale predictive evidence.

A broad trend in a column is available even to a small context. The extra
label information from narrow rank neighborhoods is a signal that subsampling
may destroy local patterns. Choose a column using only the original support,
then turn its empirical distribution into an index with smooth boundary votes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from ._balanced_context import exchange_rows
from ._metric import MetricMemory
from ._partition import Partition
from ._rank_memory import _bounds
from ._regions import Regions


# ---- Choose the ordering axis without evaluation data
AXIS_RULES = ("axis_gain", "axis_local", "axis_euclidean", "axis_adaptive", "axis_hybrid")


def _probe_counts(
    ordered: Tensor,
    order: Tensor,
    labels: Tensor,
    targets: Tensor,
    probes: Tensor,
    widths: Tensor,
    classes: int,
) -> tuple[Tensor, Tensor]:
    """Read only each probe's correct class across several tie-preserving windows."""
    d, n = ordered.shape
    left, right = _bounds(ordered, probes)
    widths = widths.view(1, -1, 1).clamp_max(n)
    center = (left + right).unsqueeze(1)
    start = ((center - widths) // 2).clamp_min_(0).minimum(n - widths)
    stop = (start + widths).maximum(right[:, None]).flatten(1)
    start = start.minimum(left[:, None]).flatten(1)
    first = torch.searchsorted(ordered, ordered.gather(1, start))
    last = torch.searchsorted(ordered, ordered.gather(1, stop - 1), right=True)
    # Avoid constructing an int64 one-hot tensor and then converting it to
    # FP32 for the cumulative sum. The two buffers are d*(n+1)*classes each.
    counts = ordered.new_zeros(d, n + 1, classes)
    counts[:, 1:].scatter_(2, labels[order].unsqueeze(-1), 1.)
    prefix = counts.cumsum(1).flatten(1)
    cols = targets.repeat(widths.size(1))
    tally = prefix.gather(1, last * classes + cols) - prefix.gather(1, first * classes + cols)
    return (
        tally.view(d, -1, len(targets)).transpose(0, 1),
        (last - first).view(d, -1, len(targets)).transpose(0, 1),
    )


@torch.no_grad()
def column_scale_gain(
    x: Tensor,
    y: Tensor,
    classes: int,
    seed: int,
    probes: int = 2048,
) -> tuple[Tensor, Tensor]:
    """Estimate predictive gains by scale and column from internal support probes.

    Returns the best lower-confidence gain over a constant class prior and
    the best over a broad rank window. Both are measured in natural log units.
    Tie groups are never split when evaluating the local class distribution.
    """
    n, d = x.shape
    if n != len(y) or min(d, probes, n) < 1 or classes < 2:
        raise ValueError("Expected a labeled support feature matrix")
    size = min(n // 4, probes)
    if size < 32:
        return x.new_zeros(d), x.new_zeros(d)
    gen = torch.Generator(device=x.device).manual_seed(seed)
    perm = torch.randperm(n, generator=gen, device=x.device)
    hold, fit = perm[:size], perm[size:]
    labels, observed = y[fit].long(), y[hold].long()
    prior = (torch.bincount(labels, minlength=classes) + 1.) / (len(fit) + classes)
    base = prior[observed]
    # Compare local predictive gains with an equal-prior broad window.
    broad = min(len(fit), max(256, len(fit) // 8))
    # Include both sorted support values and probe windows in the tile bound.
    tile = max(1, (1 << 25) // (n * classes + 8 * size))
    widths = torch.tensor((8, 32, 128, broad), device=x.device, dtype=torch.long)
    level, detail = [], []
    for part in x.float().split(tile, dim=1):
        ordered, order = part[fit].T.contiguous().sort()
        tally, total = _probe_counts(ordered, order, labels, observed, part[hold], widths, classes)
        block = ((tally + 4 * base) / (total + 4)).log()
        for target, gains in ((level, block - base.log()), (detail, block[:-1] - block[-1])):
            std, mean = torch.std_mean(gains, dim=-1, correction=0)
            target.append((mean - 2. * std / math.sqrt(size)).amax(0))
    return torch.cat(level), torch.cat(detail)


# ---- Support-only quantile contexts
@dataclass
class AxisRegions(Regions):
    """Balanced intervals in a selected column, with exact equal-value tie handling."""

    column: int
    ordered: Tensor
    euclidean_fraction: float = 0.
    rank: Tensor | None = None

    @torch.no_grad()
    def weights(
        self, queries: Tensor, neighbors: int = 32, uniform: float = 0.125, membership: Tensor | None = None,
    ) -> Tensor:
        """Integrate region overlap of a query's local rank interval in O(G + log N)."""
        if membership is not None or not len(queries) or neighbors < 1 or not 0 <= uniform <= 1:
            raise ValueError("Expected unmodified rank intervals and nonempty queries")
        n = len(self.owner)
        values = queries[:, self.column].float().contiguous()
        left = torch.searchsorted(self.ordered, values)
        right = torch.searchsorted(self.ordered, values, right=True)
        w = min(n, neighbors)
        lo = ((left + right - w) // 2).clamp(0, n - w)
        hi = (lo + w).maximum(right)
        lo = lo.minimum(left)
        cuts = torch.arange(self.groups + 1, device=queries.device) * n // self.groups
        counts = (hi[:, None].minimum(cuts[1:]) - lo[:, None].maximum(cuts[:-1])).clamp_min(0)
        weights = counts.float() / (hi - lo)[:, None]
        result = (1 - uniform) * weights + uniform / self.groups
        if self.euclidean_fraction:
            full = super().weights(queries, neighbors=neighbors, uniform=uniform)
            result = result.lerp(full, self.euclidean_fraction)
        return result


@torch.no_grad()
def axis_partition(
    x: Tensor,
    y: Tensor,
    classes: int,
    groups: int,
    k: int,
    seed: int,
    rule: str,
) -> Partition:
    """Fit one-dimensional context geometry, retaining real support rows and their labels."""
    if (rule not in AXIS_RULES or not 2 <= groups <= len(x) or groups & (groups - 1)
            or not 1 <= k <= len(x)):
        raise ValueError("Invalid column-based partition setup")
    level, detail = column_scale_gain(x, y, classes, seed)
    if rule == "axis_adaptive" and detail.max() < 0.01:
        return Partition.fit(x, y, classes, groups, k, seed, "cover")
    column = int((level if rule == "axis_gain" else detail).argmax())
    return ordered_partition(x, y, classes, groups, k, seed, column, rule)


@torch.no_grad()
def ordered_partition(
    x: Tensor,
    y: Tensor,
    classes: int,
    groups: int,
    k: int,
    seed: int,
    column: int,
    rule: str = "axis_local",
) -> Partition:
    """Build rank intervals for a fixed, previously selected ordering feature."""
    if (not 0 <= column < x.size(1) or not 2 <= groups <= len(x) or groups & (groups - 1)
            or not 1 <= k <= len(x) or rule not in AXIS_RULES):
        raise ValueError("Invalid ordering column, budget or context count")
    index = MetricMemory.fit(x, y, classes, seed, steps=0)
    n = len(x)
    gen = torch.Generator(device=x.device).manual_seed(seed)
    shuffle = torch.randperm(n, generator=gen, device=x.device)
    ordered, rank = x[shuffle, column].float().sort(stable=True)
    cuts = torch.arange(1, groups, device=x.device) * n // groups
    owner = torch.empty_like(shuffle)
    owner[shuffle[rank]] = torch.bucketize(torch.arange(n, device=x.device), cuts, right=True)
    if rule == "axis_euclidean":
        layout = Regions(index, owner, groups, groups, seed)
    else:
        fraction = .5 if rule == "axis_hybrid" else 0.
        layout = AxisRegions(index, owner, groups, groups, seed, column, ordered, fraction, shuffle[rank])
    return Partition(layout, exchange_rows(layout, k, 0.))
