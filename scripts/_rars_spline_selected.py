"""One held-out rank-spline observation for either task, after development.

For reproduction on A800, see study_rars_spline_check.py. The formal estimator
never materializes any of the unselected controls or uses query statistics.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from _rars_reg_data import Table
from _rars_reg_sources import _features
from _rars_spline_kernel import LANDMARKS, MAIN, basis, predict, select
from _rars_value_read import _center
from study_rars_value import phase


# ---- Scalar and one-hot target observations used by the original calibration
@torch.no_grad()
def measurement(x: Tensor, y: Tensor, q: Tensor, c: int, seed: int, arm: str, bills: dict) -> Tensor:
    """Generate a single predicted response and both matrix and non-matrix work counters."""
    if arm not in MAIN:
        raise ValueError("Unrecognized selection")
    rule = "mixed" if arm == "replace" else arm
    with phase(bills, "columns"):
        target = F.one_hot(y, c).double() if c else y.double()[:, None]
        a, b, tilt = select(x, target-target.mean(0), q)
        rng = torch.Generator(device=x.device).manual_seed(seed+815)
        idx = torch.randperm(len(a), device=x.device, generator=rng)[:LANDMARKS]
    with phase(bills, "local"):
        fit, recv = basis(a, b, tilt, idx, rule)
        pred, penalty = predict(fit, recv, target, rule == "fixed")
        if c:
            value = pred.float()
            result = _center(torch.stack(
                (value, (value.clamp_min(0)+.01/c).log(), 2.*torch.asinh(8.*(value-target.mean(0).float()))), 2))
        else:
            result = pred.flatten()
    bills["local"].update(penalty=penalty, groups=len(tilt), landmarks=len(idx))
    return result


def regression(
    table: Table, train: np.ndarray, ids: np.ndarray, seed: int, device: torch.device, arm: str, bill: dict,
) -> Tensor:
    """Apply exactly the training/reference transformations of the original regression bank."""
    x, q, _ = _features(table, train, ids)
    mean, std = table.y[train].mean(), table.y[train].std() or 1.
    normalized = ((table.y[train]-mean)/std).astype(np.float32)
    with phase(bill, "design"):
        a, b, y = (torch.tensor(v, device=device) for v in (x, q, normalized))
    value = measurement(a, y, b, 0, seed, arm, bill)
    return value*std+mean
