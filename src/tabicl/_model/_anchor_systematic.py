"""Use one random phase within each class to preserve ordered distributions.

For a class of m rows with budget b, select floor((j*m+s)/b), where
j=0,...,b-1 and s is uniform on {0,...,m-1}. This gives each row the same
marginal inclusion probability b/m. Any contiguous run has representation
error less than one. In particular, sorting equal records together prevents
over- or under-representing common repeats by many samples.
"""

from __future__ import annotations

import torch
from torch import Tensor

from ._active import cyclic_indices
from ._anchor_equality import _fingerprint
from ._anchor_order import _encode
from ._anchor_policy import AnchorPlan
from ._anchor_memory import _complement
from ._anchor_selection import _class_score, _spread, support_bank
from ._axis_regions import column_scale_gain


ORDERS = ("equal", "level", "local", "geometry", "linear")


def _systematic(y: Tensor, quota: Tensor, order: Tensor, gen: torch.Generator) -> Tensor:
    classes = y[quota].sort().values
    sizes = torch.bincount(y)
    keep = torch.bincount(classes, minlength=len(sizes))
    start = (sizes.cumsum(0) - sizes)[classes]
    local = torch.arange(len(quota), device=y.device) - (keep.cumsum(0) - keep)[classes]
    phase = (torch.rand(len(sizes), generator=gen, device=y.device, dtype=torch.float64) * sizes).long()
    pos = start + (local * sizes[classes] + phase[classes]) // keep[classes]
    grouped = order[y[order].argsort(stable=True)]
    return grouped[pos].sort().values


@torch.no_grad()
def ordered_plan(
    x: Tensor, y: Tensor, classes: int, k: int, seed: int, limit: int, order: str, switch: bool = False,
) -> AnchorPlan:
    """Order visible supports only. Optionally preserve the original local-impact branch."""
    if order not in ORDERS:
        raise ValueError("Unsupported ordering")
    plan = AnchorPlan.build(x, y, classes, k, seed, limit, "guided")
    if switch and plan.effective == "impact":
        return plan
    ids = _complement(plan.probes[None], len(x))[0]
    x, y = x[ids].float(), y[ids].long()
    gen = torch.Generator(device=x.device).manual_seed(seed + 449)
    phase_rng = torch.Generator(device=x.device).manual_seed(seed + 420)
    quota = cyclic_indices(y, k, seed, 0)
    coeff = torch.randint(1, 2**62, (x.size(1),), device=x.device, generator=gen, dtype=torch.long) | 1
    # Hash is only a sort key for tie breaking. No label aggregation uses it.
    permutation = _fingerprint(x, coeff).argsort(stable=True)
    if order == "level":
        level = column_scale_gain(x, y, classes, seed)[0]
        columns = level.topk(min(3, x.size(1))).indices
        for column in columns.flip(0):
            permutation = permutation[x[permutation, column].argsort(stable=True)]
    elif order == "local" and plan.order is not None:
        pair = x[:, [plan.order.first, plan.order.second]]
        value = _encode(pair, pair)[0].flatten()
        permutation = permutation[value[permutation].argsort(stable=True)]
    elif order in ("geometry", "linear"):
        z = support_bank(x, y, classes, seed).bank
        value = _spread(z, gen) if order == "geometry" else _class_score(z, y, classes, ridge=True)
        permutation = permutation[value[permutation].argsort(stable=True)]
    picked = _systematic(y, quota, permutation, phase_rng)
    return AnchorPlan(ids[picked], plan.probes, plan.order, order, None)
