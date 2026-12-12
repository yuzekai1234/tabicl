"""Shared context construction for the research estimator and quality controls."""

from __future__ import annotations

from torch import Tensor

from ._axis_regions import AXIS_RULES, axis_partition
from ._neighborhood_cut import RULES, neighborhood_partition
from ._partition import Partition
from ._support_value import thin_partition


# ---- Support-only construction
GEOMETRIES = ("pca", *RULES, *AXIS_RULES)


def build_partition(
    x: Tensor,
    labels: Tensor,
    classes: int,
    groups: int,
    k: int,
    seed: int,
    allocation: str,
    geometry: str,
    thinning: str,
) -> Partition:
    """Construct a context index, optionally changing which rows get deep slots.

    Every component sees only preprocessed support features and support
    labels. A fixed seed can control the same allocation in a repeated test.
    """
    if geometry not in GEOMETRIES or thinning not in ("random", "value"):
        raise ValueError("Unsupported partition geometry or within-region selection")
    if allocation != "cover" and (geometry != "pca" or thinning != "random"):
        raise ValueError("Guided partitions require allocation='cover'")
    if geometry in AXIS_RULES:
        plan = axis_partition(x, labels, classes, groups, k, seed, geometry)
    elif geometry in RULES:
        plan = neighborhood_partition(x, labels, classes, groups, k, seed, geometry)
    else:
        plan = Partition.fit(x, labels, classes, groups, k, seed, allocation)
    if thinning == "value" and groups * k < len(x):
        plan = thin_partition(plan, "value")
    return plan
