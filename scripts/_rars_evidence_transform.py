"""Calibration of finite forest counts in an unchanged linear likelihood.

Use through the "tree" treatment of study_rars_scope.py. No new forest
is fitted. All transforms are pointwise in a given measurement, so no
query or receiver row can change the features of another.
"""

from __future__ import annotations

import torch
from torch import Tensor

from _rars_value_fit import Measurements


def transform(scores: Tensor, name: str) -> Tensor:
    """Map one centered log-mass observation to a regularized contrast."""
    if name == "base":
        return scores
    if name == "asinh":
        x = 2. * (scores / 2.).asinh()
    elif name == "soft":
        x = 2. * scores.sigmoid()
    elif name == "root":
        x = 4. * scores.softmax(1).sqrt()
    elif name == "power":
        x = 4. * scores.softmax(1).pow(.25)
    elif name == "logit":
        p = scores.softmax(1).clamp(1.e-5, 1. - 1.e-5)
        x = p.logit()
    else:
        p = scores.softmax(1)
        c = p.size(1)
        # ExtraTrees probabilities were stored after adding a total .002 mass.
        # Restore effective vote masses, then use the given pseudocount.
        vote = (1.002 * p - .002 / c).clamp_min(0.) * 64.
        weight = {"unit": 1./c, "half": .5, "laplace": 1., "heavy": 4.}[name]
        x = (vote + weight).log()
    return x - x.mean(1, keepdim=True)


def regularize(inputs: Measurements, name: str) -> Measurements:
    """Apply the same treatment to both calibration and prediction arrays."""
    y = inputs[-1]
    if y.size(2) != 2:
        raise ValueError("Expected a fixed pair of tree observations")
    first, second = name.split("_")
    out = torch.stack((transform(y[:, :, 0], first), transform(y[:, :, 1], second)), 2)
    return inputs[:-1] + [out]
