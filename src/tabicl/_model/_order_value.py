"""Class-conditional thinning with rank-local deletion costs.

For a supported ordering, a row has high influence if its label is unusual
in the rank windows of many surrounding probes. Window membership is fixed
during a single deletion. Never split a tie in a neighborhood read.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from ._axis_regions import AxisRegions


# ---- Interval sums of exact fixed-window deletion costs
def _intervals(ordered: Tensor, width: int) -> tuple[Tensor, Tensor]:
    """Mirror _local_counts on a single column, including the two boundary ties."""
    n = len(ordered)
    left = torch.searchsorted(ordered, ordered)
    right = torch.searchsorted(ordered, ordered, right=True)
    lo = ((left + right - width) // 2).clamp(0, n - width)
    hi = lo + width
    first = torch.searchsorted(ordered, ordered[lo.minimum(left)])
    stop = torch.searchsorted(ordered, ordered[hi.maximum(right) - 1], right=True)
    return first, stop


@torch.no_grad()
def order_value(layout: AxisRegions, widths: tuple[int, ...] = (8, 32, 128)) -> Tensor:
    """Sum every support probe's leave-one-out influence on each of its neighbors.

    For a probe with posterior p and total weight Z (one uniform pseudocount),
    deleting a different row of class c has squared effect
    (1 + ||p||² - 2 p_c) / (Z - 1)². The effect is constant within a class
    and a probe window. The two endpoints move monotonically
    with a probe's rank. One prefix sum gives the cost over all probes
    containing a position. Remove the self contribution once.
    """
    n, classes = len(layout.owner), layout.index.classes
    if n < 2 or not widths or min(widths) < 2:
        raise ValueError("Need at least two rows and two ranks per window")
    # Use the original ordering, even for extreme values clipped in the
    # multivariate memory. AxisRegions stores its stable support permutation.
    rank = layout.rank
    if rank is None or len(rank) != n:
        raise ValueError("Rank-local thinning needs the original support permutation")
    y = layout.index.labels[rank].long()
    one = F.one_hot(y, classes).float()
    prefix = F.pad(one.cumsum(0), (0, 0, 1, 0))
    score = one.new_zeros(n)
    for width in widths:
        begin, end = _intervals(layout.ordered, min(n, width))
        count = (end - begin).float()[:, None]
        posterior = (prefix[end] - prefix[begin] - one + 1. / classes) / count
        effect = (1 + posterior.square().sum(1, keepdim=True) - 2 * posterior).clamp_min(0.) / (count - 1).square()
        pos = torch.arange(n, device=y.device)
        first = torch.searchsorted(end, pos, right=True)
        stop = torch.searchsorted(begin, pos, right=True)
        cumulative = F.pad(effect.cumsum(0, dtype=torch.float64), (0, 0, 1, 0))
        total = cumulative[stop, y] - cumulative[first, y] - effect[pos, y]
        score.add_(total.float().clamp_min(0.))
    return score.new_zeros(n).scatter_(0, rank, score)
