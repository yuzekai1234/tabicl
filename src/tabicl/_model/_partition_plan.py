"""Shared context construction for the research estimator and quality controls."""

from __future__ import annotations

from torch import Tensor

from ._axis_evidence import axis_evidence
from ._axis_regions import AXIS_RULES, AxisRegions, axis_partition, ordered_partition
from ._neighborhood_cut import RULES, neighborhood_partition
from ._partition import Partition
from ._support_value import thin_partition


# ---- Support-only construction
GATES = ("gate_strict", "gate_extra", "gate_margin", "gate_resolved", "gate_continuous")
GEOMETRIES = ("pca", *RULES, *AXIS_RULES, *GATES)
SELECTIONS = ("random", "value", "regional", "matched")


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
    if geometry not in GEOMETRIES or thinning not in SELECTIONS:
        raise ValueError("Unsupported partition geometry or within-region selection")
    if allocation != "cover" and (geometry != "pca" or thinning != "random"):
        raise ValueError("Guided partitions require allocation='cover'")
    if geometry in GATES:
        signal = axis_evidence(x, labels, classes, seed) if len(x) >= 128 else None
        if signal is not None and signal.prefer_order(geometry):
            plan = ordered_partition(x, labels, classes, groups, k, seed, signal.column)
        else:
            plan = neighborhood_partition(x, labels, classes, groups, k, seed, "retain")
    elif geometry in AXIS_RULES:
        plan = axis_partition(x, labels, classes, groups, k, seed, geometry)
    elif geometry in RULES:
        plan = neighborhood_partition(x, labels, classes, groups, k, seed, geometry)
    else:
        plan = Partition.fit(x, labels, classes, groups, k, seed, allocation)
    value = thinning == "value" or (thinning == "regional" and not isinstance(plan.layout, AxisRegions))
    if (value or thinning == "matched") and groups * k < len(x):
        plan = thin_partition(plan, "matched" if thinning == "matched" else "value")
    return plan
