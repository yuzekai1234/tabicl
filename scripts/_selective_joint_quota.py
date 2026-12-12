"""Label quotas when both the active and omitted sets serve as predictors.

Used by study_selective_joint_quota.py. Keep the K source labels themselves
unchanged. The two count terms are a variance proxy, not a loss estimate for
the transformer. Existing support IDs are retained whenever feasible.
"""

from __future__ import annotations

import torch
from torch import Tensor

from tabicl._model._anchor_policy import AnchorPlan

# ---- Importance exponent and relative cost of a missing omitted label
SETTINGS = {
    "equal": (0., 1.),
    "middle": (.5, 1.),
    "mass": (1., 1.),
    "light": (1.5, 1.),
    "quarter": (0., .25),
    "weighted": (1., .25),
    "scarce": (1., 4.),
}
RULES = ("floor", "plain", *SETTINGS)


@torch.no_grad()
def joint_rows(y: Tensor, ids: Tensor, c: int, seed: int, power: float, beta: float) -> Tensor:
    """Minimize a separable two-bank cost with class coverage and a fixed K.

    For m labels of a class, q assigned to the active bank costs
    m**power * (1/(q+1) + beta/(m-q+1)). Successive benefits decrease,
    so the top K marginal benefits solve the integer problem. Within
    a class, keep preselected IDs first, with seeded random tie breaking.
    """
    if (y.ndim != 1 or ids.ndim != 1 or ids.device != y.device or not c <= len(ids) <= len(y)
            or not 0. <= power <= 2. or beta < 0):
        raise ValueError("Expected a fixed support budget with room for every class")
    labels = y.long()
    total = torch.bincount(labels, minlength=c)
    gen = torch.Generator(device=y.device).manual_seed(seed + 10117)
    pool = torch.randperm(len(y), device=y.device, generator=gen)
    outside = torch.ones(len(y), device=y.device, dtype=torch.long)
    outside[ids] = 0
    # Order within a class only controls the ID choice. The quota is
    # independent of these priorities up to exactly equal costs.
    by_label = pool[(2 * labels[pool] + outside[pool]).argsort(stable=True)]
    ranks = torch.arange(1, len(y) + 1, device=y.device) - (total.cumsum(0) - total)[labels[by_label]]
    rank = torch.empty_like(ranks)
    rank[by_label] = ranks
    m = total[labels[pool]].double()
    j = rank[pool].double()
    gain = m.pow(power) * (1. / (j * (j + 1.)) - beta / ((m - j + 1.) * (m - j + 2.)))
    gain.masked_fill_(j == 1., torch.inf)
    keep = gain.argsort(descending=True, stable=True)[:len(ids)]
    return pool[keep].sort().values


def choose(
    x: Tensor, y: Tensor, c: int, k: int, seed: int, limit: int, selection: str,
) -> tuple[Tensor, Tensor]:
    """Choose the K prefix before the omitted bank, without observing prediction rows."""
    if selection not in RULES:
        raise ValueError("Unknown quota method")
    plan = AnchorPlan.build(x, y, c, k, seed, limit, "sample", 0 if selection == "plain" else 2048)
    ids = plan.ids
    if selection in SETTINGS:
        ids = joint_rows(y, ids, c, seed, *SETTINGS[selection])
    return ids, plan.probes[:0]
