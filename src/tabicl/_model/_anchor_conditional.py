"""Calibrate the extra information of shallow votes conditional on local evidence.

The gates use only centered logits or label counts from the appropriate bank.
Probe labels never appear in their construction. Shared coefficients shrink
toward zero interactions and the identity coefficient for the deep logits.
The score for a single query is independent of all other query predictions.
"""

from __future__ import annotations

import torch
from torch import Tensor


# ---- Small, bounded, class-symmetric gate variables
def _impurity(p: Tensor) -> Tensor:
    return (1. - p.square().sum(1, keepdim=True)) * (p.size(1) / (p.size(1) - 1))


def _disagree(p: Tensor, q: Tensor) -> Tensor:
    return (p - q).abs().sum(1, keepdim=True) * .5


def gate_values(terms: dict[str, Tensor]) -> dict[str, Tensor]:
    """Compute task-independent uncertainty, disagreement and duplicate evidence."""
    deep = terms["deep"].softmax(1)
    neighborhood = terms["pool16"].softmax(1)
    local = terms["pair8"].softmax(1)
    delta = terms["delta16"].softmax(1)
    return {
        "uncertain": _impurity(deep),
        "local": _impurity(neighborhood),
        "conflict": _disagree(deep, neighborhood),
        "missing": 1. - _impurity(delta),
        "rankgap": _disagree(local, neighborhood),
        "near": _disagree(neighborhood, terms["pool4"].softmax(1)),
        "duplicate": 1. - _impurity(terms["exact1"].softmax(1)),
    }


MODES = {
    "static": (),
    "uncertain": ("uncertain",),
    "missing": ("missing",),
    "conflict": ("conflict",),
    "local": ("local",),
    "repeat": ("duplicate",),
    "paired": ("missing", "conflict"),
    "joint": ("uncertain", "local", "missing", "conflict", "rankgap", "near", "duplicate"),
}


def interactions(
    terms: dict[str, Tensor],
    gates: dict[str, Tensor],
    mode: str,
    strength: float,
    groups: tuple[str, ...] = ("deep", "pool", "delta", "pair", "exact"),
) -> dict[str, Tensor]:
    """Form bounded interaction terms, sharing one small readout across the classes."""
    if mode not in MODES or not 0 <= strength <= 2. or not groups:
        raise ValueError("Invalid conditional readout")
    return {
        "gate_" + gate + "_" + name: value * ((gates[gate] - .5) * strength)
        for gate in MODES[mode] for name, value in terms.items() if name.startswith(groups)
    }
