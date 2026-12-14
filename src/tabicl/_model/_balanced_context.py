"""Conserve support coverage while exchanging rows between balanced views.

Each of G views starts with up to K distinct members of its own region.
Equal-sized subsets are exchanged with other regions, not sampled again.
When G*K >= N, all rows occur in at least one context. When G*K <= N,
every slot is distinct. The guarantee uses regions differing by at most
one in size, with exactly one view per region.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from ._regions import Regions, _draw


# ---- Balanced exchange
@torch.no_grad()
def exchange_rows(layout: Regions, k: int, reserve: float = 0.125) -> Tensor:
    """Build one fixed-size context per region, maximizing the number of distinct supports.

    Parameters
    ----------
    layout : Regions
        Approximately equal-sized regions, one per view.
    k : int
        Budget per view. Surplus slots when G*K > N are filled globally.
    reserve : float
        Target minimum fraction of out-of-region rows. Each region sends
        and receives the same number. Additional slots already required
        by larger budgets reduce the necessary volume of exchange.
    """
    groups, n = layout.groups, len(layout.owner)
    if layout.views != groups or groups < 2 or not 1 <= k <= n or not 0 <= reserve < 1:
        raise ValueError("Expected one view per region and a valid context budget")
    counts = torch.bincount(layout.owner, minlength=groups)
    if int(counts.min()) < 1 or int(counts.max()) - int(counts.min()) > 1:
        raise ValueError("Exchange requires balanced regions")
    # For ragged groups, at most one more slot may be foreign to smaller groups.
    exchange = max(0, int(reserve * k) - max(0, k - int(counts.max())))
    exchange = min(exchange, int(counts.min()))
    device = layout.owner.device
    gen = torch.Generator(device=device).manual_seed(layout.seed + 314)
    all_ids = torch.arange(n, device=device)
    local, exports = [], []
    for i in range(groups):
        region = all_ids[layout.owner == i]
        picked = _draw(region, layout.index.labels, min(k, len(region)), layout.seed + i, 0)
        if exchange:
            keep = _draw(picked, layout.index.labels, len(picked) - exchange, layout.seed + i + 2 * groups, 0)
            mask = torch.ones(n, device=device, dtype=torch.bool)
            mask[keep] = False
            sent = picked[mask[picked]]
            exports.append(sent[torch.randperm(exchange, generator=gen, device=device)])
            local.append(keep)
        else:
            local.append(picked)
    if exchange:
        # For each column use a nonzero cyclic shift: every slot moves to a
        # different region, each recipient obtains exactly 'exchange' rows.
        rows = torch.arange(groups, device=device)[:, None]
        col = torch.arange(exchange, device=device)
        src = (rows - 1 - col.remainder(groups - 1)) % groups
        imports = torch.stack(exports)[src, col]
    result = []
    for i, chosen in enumerate(local):
        if exchange:
            chosen = torch.cat((chosen, imports[i]))
        if len(chosen) < k:
            # Duplicate only if coverage is already saturated. Keep out-of-region
            # rows when possible, taking back emitted rows last near K = N.
            free = torch.ones(n, device=device, dtype=torch.bool)
            free[chosen] = False
            foreign = all_ids[free & (layout.owner != i)]
            count = min(len(foreign), k - len(chosen))
            extra = _draw(foreign, layout.index.labels, count, layout.seed + groups + i, 0)
            chosen = torch.cat((chosen, extra))
            if len(chosen) < k:
                free[extra] = False
                own = all_ids[free]
                extra = _draw(own, layout.index.labels, k - len(chosen), layout.seed + 3 * groups + i, 0)
                chosen = torch.cat((chosen, extra))
        result.append(chosen.sort().values)
    return torch.stack(result)


# ---- Row-to-view routing
def assignment(layout: Regions, rows: Tensor) -> Tensor:
    """Split each retrieved row's vote among the views that actually contain it.

    Rows without a deep state still vote for the view of their own region.
    The returned matrix is row stochastic, including under replicated views.
    """
    n, v = len(layout.owner), layout.views
    if rows.ndim != 2 or rows.size(0) != v or not 1 <= rows.size(1) <= n:
        raise ValueError("Unexpected support allocation")
    active = torch.zeros(v, n, device=rows.device, dtype=torch.float32)
    active.scatter_(1, rows, 1.)
    count = active.sum(0)
    fallback = F.one_hot(layout.owner, layout.groups).float()
    replica = v // layout.groups
    fallback = fallback.repeat(1, replica) / replica
    return torch.where(count[:, None] > 0, active.T / count[:, None].clamp_min(1), fallback)
