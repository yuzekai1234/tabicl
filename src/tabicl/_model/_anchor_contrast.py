"""Write an independent local class prior into native ICL row coordinates.

Use the original lookup table of the frozen label embedding to express a
difference between two distributions, so its affine bias cancels. The
training labels are always added in their original form. This operation
does not create support positions or alter the column encoder.
"""

from __future__ import annotations

import torch
from torch import Tensor

from .learning import ICLearning


# ---- A contrast in the model's own label coordinates
@torch.no_grad()
def label_contrast(predictor: ICLearning, evidence: Tensor, k: int) -> Tensor:
    """Map local class log odds relative to the average active posterior into row space.

    Parameters
    ----------
    predictor : ICLearning
        Frozen native-class predictor with a one-hot linear label map.
    evidence : Tensor of shape (rows, classes)
        Independent logits, with K active rows first. No query statistics
        are used for the reference probability.
    k : int
        Support rows already selected by the global policy.
    """
    if (evidence.ndim != 2 or not 0 < k < len(evidence)
            or not 2 <= evidence.size(1) <= predictor.max_classes):
        raise ValueError("Need K active rows followed by queries and native logits")
    with torch.autocast(evidence.device.type, enabled=False):
        prob = evidence.float().softmax(-1)
        contrast = prob - prob[:k].mean(0)
        return contrast @ predictor.y_encoder.weight[:, :prob.size(1)].float().T


@torch.no_grad()
def write_contrast(
    active: Tensor,
    query: Tensor,
    contrast: Tensor,
    support_gain: float,
    query_gain: float,
) -> tuple[Tensor, Tensor]:
    """Add the contrast on just the support side, query side or both."""
    if (active.ndim != 2 or query.ndim != 2 or active.size(1) != query.size(1)
            or contrast.shape != (len(active) + len(query), active.size(1))):
        raise ValueError("Incompatible active and query shapes")
    k = len(active)
    support = active if not support_gain else (active.float() + support_gain * contrast[:k]).to(active.dtype)
    test = query if not query_gain else (query.float() + query_gain * contrast[k:]).to(query.dtype)
    return support, test
