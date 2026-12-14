"""Replay a receiver's existing calibration on its own fitting references.

Use via study_rars_functional.py and study_rars_reg_functional.py in partial
mode. The reference arrays are never supplied as additional ICL tokens.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

import _rars_rei_recipe as recipe
from _rars_evidence_transform import regularize
from _rars_links import _fourier
from _rars_unified import EvidenceField
from _rars_value_fit import Measurements, Readout, estimate, importance


# ---- Classification uses joint classes, even when two native digits are needed
def categorical(
    full: Tensor,
    y: Tensor,
    u: Tensor,
    read: Readout,
    field: EvidenceField,
    measurements: list[Measurements],
) -> tuple[Tensor, list[Tensor]]:
    """Score fitting halves with the identical coefficient map used at their recipients."""
    active, omitted, _ = measurements
    active = regularize(active, "base_root")
    omitted = regularize(omitted, "base_root")
    order, k, c = field.order, len(y), read.logits.size(1)
    counts = torch.bincount(u, minlength=c)
    one, two = order.tensor_split(2)
    target = F.one_hot(y.long(), c).float()
    scale = (read.parts - read.parts.mean(1, keepdim=True)).flatten(1)
    refs = []
    p = (read.logits-recipe.prior(full, y, c)).softmax(1)
    pi = target.mean(0)
    for fit, shared, apply in ((two, one, one), (one, two, two), (order, slice(k), slice(k, None))):
        z = y[fit]
        prior = counts + torch.bincount(z, minlength=c)*(k/len(fit))
        weights = torch.cat((.5*importance(z, prior), .5*importance(u, prior)))
        recv = [a[fit] for a in active]
        design = [torch.cat((a, b)) for a, b in zip(recv, omitted, strict=True)]
        _, parts = estimate(design, torch.cat((z, u)), prior, recv, 4., weights)
        del design
        # Use the same energy adjustment as in the incoming field. For queries this
        # uses all supports, never test rows.
        gain = ((p[shared]-pi).norm()/scale[shared].norm().clamp_min(.001)).clamp_max(100.)
        torch.testing.assert_close(scale[apply]*gain, field.scores[apply], rtol=1.e-6, atol=1.e-7)
        refs.append((parts-parts.mean(1, keepdim=True)).flatten(1)*gain)
    return target, refs


# ---- Continuous coordinates use the original 22 held-out scores and coefficients
def continuous(
    y: Tensor,
    mean: float,
    scale: float,
    field: EvidenceField,
    basis: Tensor,
    weights: Tensor,
) -> tuple[Tensor, list[Tensor]]:
    """Apply the existing recipient's convex weights only to its fit rows."""
    if len(field.order) != y.numel() or len(weights) != 3 or scale <= 0.:
        raise ValueError("Invalid training design")
    order, k = field.order, y.numel()
    one, two = order.tensor_split(2)

    def features(z: Tensor) -> Tensor:
        # This is a fit-only matrix. There are no appended queries or fold order of its own.
        z = z.float()
        return torch.cat((z[:, None], _fourier(z)*recipe.KERNEL), dim=1)

    refs = []
    for (fit, apply), w in zip(((two, one), (one, two), (order, slice(k, None))), weights, strict=True):
        # Replay all three original measurement endpoints including the query.
        native = ((basis[apply]@w - mean)/scale).float()
        torch.testing.assert_close(features(native), field.scores[apply], rtol=1.e-5, atol=1.e-6)
        refs.append(features((basis[fit]@w - mean)/scale))
    return features(y.reshape(-1)), refs
