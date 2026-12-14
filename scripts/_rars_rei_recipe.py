"""Frozen recipe for the joint residual-evidence experiments on A800.

The predictors and both paired benchmark drivers import the same functions.
All changes are applied before the unmodified ICL stack. Training labels are
never altered. This module takes neither a dataset identifier nor outcomes.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from _rars_evidence_transform import regularize
from _rars_kernel_rei import real_field
from _rars_reg_reader import Evidence
from _rars_unified import EvidenceField, class_field, inject, scalar_field
from _rars_value_fit import Measurements, Readout, pooled
from _rars_value_write import prior


# ---- One operator. The penalty differs for probability-scaled and continuous coordinates.
LAMBDA = 4.
REAL_LAMBDA = 8.
STEP = .5
SEED = 5119
CLASS_WEIGHT = .60
WIDTH = 128
KERNEL = .5
ATTENUATION = .025
COMPONENTS = ("no_native", "no_frame", "uncorrected", "isometric", "shuffle", "flip")
REMOVALS = {"no_native": "native", "no_frame": "new", "uncorrected": "residual", "isometric": "both"}


def _permute(order: Tensor, data: Tensor) -> Tensor:
    """Break only the correspondence to selected training rows within a receiver fold."""
    rng = torch.Generator(device=data.device).manual_seed(257)
    altered = data.clone()
    for group in order.tensor_split(2):
        perm = torch.randperm(len(group), device=order.device, generator=rng)
        altered[group] = data[group[perm]]
    return altered


def update(hidden: Tensor, field: EvidenceField, arm: str = "proposed", *, lam: float = LAMBDA) -> Tensor:
    """Return a displacement in frozen row units. Assumes the original row ordering."""
    if arm not in ("proposed", *COMPONENTS):
        raise ValueError("Invalid write intervention")
    d = inject(hidden, field, lam=lam, gain=STEP, seed=SEED, ablate=REMOVALS.get(arm, "none"))
    if arm == "flip":
        return -d
    if arm == "shuffle":
        return _permute(field.order, d)
    return d


# ---- Discrete adapter: one likelihood, one set of centered coordinates
def calibrate(
    target: Tensor, other: Tensor, order: Tensor, measurements: list[Measurements],
) -> Readout:
    """Cross-fit with finite-vote tree evidence represented by square-root probabilities."""
    if len(measurements) != 3 or any(len(m) != 5 for m in measurements):
        raise ValueError("Expected two training populations and one refit with five groups")
    calibrated = [regularize(group, "base_root") for group in measurements]
    return pooled(target, other, order, *calibrated)


def categorical(full: Tensor, target: Tensor, read: Readout, order: Tensor) -> EvidenceField:
    """Do not discard the joint vocabulary even when a native head uses only one digit."""
    c = read.logits.size(1)
    p = (read.logits - prior(full, target, c)).softmax(1)
    return class_field(read.parts, p, target, order)


# ---- Continuous adapter: location and a bounded embedding of that same observation
def confidence(target: np.ndarray, read: Evidence) -> float:
    """Original attenuation for nearly deterministic training evidence."""
    scale = target.std() or 1.
    return float(-np.expm1(-read.risk / (ATTENUATION * scale)))


def continuous(
    mean: float, scale: float, read: Evidence, reliability: float, *, linear: bool = False,
) -> EvidenceField:
    """Standardize using the same selected rows as the frozen estimator."""
    z = read.coordinates(mean, scale)
    if linear:
        return scalar_field(z, read.order, reliability)
    return real_field(z, read.order, reliability, KERNEL)


def weight(sd: np.ndarray, read: Evidence, context: int = WIDTH) -> np.ndarray:
    """One reliability vector per query block. Share this vector in matched comparisons."""
    width = np.maximum(sd, np.finfo(np.float64).eps * max(read.risk, 1.))
    regularized = np.sqrt((width**2 + read.risk**2) / 2.)
    sigma = regularized * (1. + context / len(read.order))
    cap = 1. / (1. + (read.disagreement / (2. * width))**2)
    return cap / (1. + (read.risk**2 + read.disagreement**2) / sigma**2)


def combine(value: np.ndarray, alpha: np.ndarray, read: Evidence) -> np.ndarray:
    """Apply the same independent all-row readout to either ICL state."""
    if value.shape != alpha.shape or value.shape != read.refit.shape:
        raise ValueError("One prediction and weight per query are required")
    return value + alpha * (read.refit - value)
