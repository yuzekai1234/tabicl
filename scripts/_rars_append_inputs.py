"""Matched feature appending for two frozen ICL tasks on A800.

Used by study_rars_union_inputs.py and study_rars_reg_union_inputs.py.
A receiver is normalized using the same training half as in the earlier
column controls. None of the moments below see a query row.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_unified import EvidenceField


# ---- Only the forecast has a task-specific link
COMMON = ("empty_forecast", "forecast", "empty_field", "field")
CATEGORY = (*COMMON, "odds")
ZEROS = {"empty_forecast", "empty_field"}


def standardize(x: Tensor, order: Tensor) -> Tensor:
    """Preserve the earlier matched-column centering and scale safeguards."""
    k = len(order)
    if x.ndim != 2 or not 2 <= k < len(x) or not x.size(1) or x.device != order.device:
        raise ValueError("Training reference and columns must be aligned")
    out = torch.empty_like(x)
    for group, dest in [(fold, fold) for fold in order.tensor_split(2)] + [(order, slice(k, None))]:
        scale, mean = torch.std_mean(x[group], dim=0, unbiased=False)
        out[dest] = ((x[dest]-mean)/scale.clamp_min(.01)).clamp(-5., 5.)
    return out


def features(field: EvidenceField, p: Tensor | None = None, group: int = 3) -> dict[str, Tensor]:
    """Append a scalar/independent probability vector or all native evidence coordinates."""
    t, order = field.scores, field.order
    if group != 3:
        raise ValueError("The locked v2 inputs have groups of three columns")
    if p is not None and (p.ndim != 2 or len(p) != len(t) or p.size(1) < 2):
        raise ValueError("A probability vector over all original classes is required")
    forecast = t[:, :1] if p is None else p[:, :-1]
    scalar = standardize(forecast, order)
    raw = standardize(t, order)
    packed = F.pad(raw, (0, (-raw.size(1)) % group)).reshape(len(t), -1, group)
    result = dict(empty_forecast=torch.zeros_like(scalar), forecast=scalar,
                  empty_field=torch.zeros_like(packed), field=packed)
    if p is not None:
        log = p.clamp_min(1.e-6).log()
        result["odds"] = standardize(log[:, :-1]-log[:, -1:], order)
    if not all(torch.isfinite(v).all() for v in result.values()):
        raise ValueError("Nonfinite feature")
    return result


def matched(bills: dict) -> None:
    """Require empty channels and their active counterparts to have identical matrix costs."""
    if (bills["empty_field"] != bills["field"] or bills["empty_forecast"] != bills["forecast"]
            or bills.get("odds", bills["forecast"]) != bills["forecast"]):
        raise ValueError("Width or price mismatch")
