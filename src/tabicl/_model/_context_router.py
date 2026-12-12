"""Learn how to route queries before running any deep context.

The router sees full-table feature distances, region assignments and support
labels. It cannot read production query labels or deep predictions. A shared
function adjusts an analytic baseline using neighborhood statistics at several
scales. Policy gradients come from the final prediction loss through the
mixture of frozen local classifiers, with no auxiliary reconstruction loss.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ._regions import Regions


# ---- Class-independent features for each region
WINDOWS = (4, 16, 64, 128)
CHANNELS = 13


def _gap(p: Tensor, q: Tensor) -> Tensor:
    return (p - q).abs().sum(-1) * 0.5


@torch.no_grad()
def _statistics(
    layout: Regions, rows: Tensor, queries: Tensor,
) -> tuple[Tensor, Tensor]:
    """Compute per-query, per-view, multiscale diagnostics from support data."""
    index, groups = layout.index, layout.groups
    n, k = len(layout.owner), rows.size(1)
    if rows.shape != (groups, k) or not 1 <= k <= n or groups != layout.views:
        raise ValueError("Expected one active context per region")
    if not len(queries) or queries.ndim != 2 or queries.size(1) != index.bank.size(1):
        raise ValueError("Query features do not match the full memory")
    with torch.autocast(queries.device.type, enabled=False):
        active = torch.zeros(groups, n, device=rows.device).scatter_(1, rows, 1.).T
        owner = F.one_hot(layout.owner, groups).float()
        labels = F.one_hot(index.labels.long(), index.classes).float()
        prior = labels.mean(0)
        context = labels[rows].mean(1)
        prior_shift = _gap(context, prior)
        z = ((queries.float() - index.mean) / index.scale).clamp(-6, 6)
        weighted = index.bank * index.precision
        norms = (weighted * index.bank).sum(1)
        count = min(n, 32)
        ranks = torch.arange(1, count + 1, device=z.device).float().reciprocal()
        ranks = ranks / ranks.sum()
        pieces, starts = [], []
        for q in z.split(max(1, min(512, (1 << 22) // n))):
            score = torch.addmm(-norms, q, weighted.T, alpha=2)
            # Keep the exact 32-neighbor baseline even when many rows tie.
            first = score.topk(count, dim=1).indices
            base = (owner[first] * ranks[None, :, None]).sum(1)
            weights = 0.875 * base + 0.125 / groups
            starts.append(weights)
            vals, neighbors = score.topk(min(n, max(WINDOWS)), dim=1)
            distance = ((q.square() @ index.precision)[:, None] - vals).clamp_min(0.)
            membership = active[neighbors]
            local = owner[neighbors]
            target = labels[neighbors]
            multi = []
            for size in WINDOWS:
                s = min(n, size)
                mark = membership[:, :s]
                share = mark.mean(1)
                freq = local[:, :s].mean(1)
                physical = (mark * local[:, :s]).mean(1)
                observed = target[:, :s].mean(1, keepdim=True)
                covered = mark.transpose(1, 2) @ target[:, :s]
                # One query-local pseudo-observation makes an empty subset
                # neutral. The coverage features expose that absence explicitly.
                empirical = (covered + observed) / (covered.sum(-1, keepdim=True) + 1)
                dist = distance[:, :s]
                relative = dist / dist[:, -1:].clamp_min(1e-6)
                nearest = (relative[..., None] + (1 - mark)).amin(1).clamp_max(1.)
                density = relative.mean(1, keepdim=True)
                gini = 1 - observed.square().sum(-1)
                stats = (
                    weights, freq, share, physical, nearest,
                    density.expand_as(share), gini.expand_as(share),
                    _gap(empirical, observed), _gap(context, observed), prior_shift.expand_as(share),
                    torch.full_like(share, k / n), torch.full_like(share, math.log(n) / 10),
                    torch.full_like(share, math.log(size) / 5),
                )
                multi.append(torch.stack(stats, dim=-1))
            pieces.append(torch.stack(multi, dim=2))
        return torch.cat(starts), torch.cat(pieces)


# ---- Trainable routing residual
class ContextRouter(nn.Module):
    """A trainable residual on the logarithm of the original view responsibilities.

    Parameters
    ----------
    width : int, default=32
        Channels per scale. Parameters are shared by views and classes.
    """

    def __init__(self, width: int = 32):
        super().__init__()
        if width < 1:
            raise ValueError("Expected positive router width")
        self.config = dict(width=width)
        self.local = nn.Sequential(nn.Linear(CHANNELS, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.route = nn.Sequential(nn.Linear(width * 3, width), nn.SiLU(), nn.Linear(width, 1))
        nn.init.zeros_(self.route[-1].weight)
        nn.init.zeros_(self.route[-1].bias)

    def forward(self, layout: Regions, rows: Tensor, queries: Tensor) -> Tensor:
        """Produce an independent distribution on contexts for each query."""
        base, data = _statistics(layout, rows, queries)
        with torch.autocast(queries.device.type, enabled=False):
            latent = self.local(data)
            by_view = latent.mean(2)
            global_summary = by_view.mean(1, keepdim=True).expand_as(by_view)
            features = torch.cat((by_view, latent.amax(2), global_summary), dim=-1)
            shift = self.route(features).squeeze(-1)
            return (base.log() + 3. * (shift / 3.).tanh()).softmax(1)
