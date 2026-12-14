"""Transfer two scalars from a smaller context strictly inside the selected training rows.

Used by study_rars_inner_context.py and study_rars_reg_inner_context.py.
The model and all full-context support representations remain untouched.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np
import torch
from torch import Tensor


# ---- Shared policy and intervention grid
CAP = 1024
DOSE = (0., 1., 2.)
SHIFT = (-2., -1., 0., 1., 2.)
STATES = ("off", "zero", "one", "double")
MAIN = ("joint", "scale", "written", "native")
MODES = ("old", *MAIN, "shuffle")


@dataclass(frozen=True)
class Setting:
    """Query displacement factor and shift of the shallow mixing log odds."""

    dose: float = 1.
    shift: float = 0.


def partition(k: int) -> tuple[np.ndarray, np.ndarray]:
    """Preserve the relative order of each training-only sample."""
    if k < 4:
        raise ValueError("Too few selected rows")
    sample = np.random.default_rng(5969).permutation(k)[:CAP]
    cut = len(sample)-(len(sample)+3)//4
    return np.sort(sample[:cut]), np.sort(sample[cut:])


def odds(weight: float | np.ndarray, change: float) -> float | np.ndarray:
    """Transport the shift to each task's own original output formula."""
    if not math.isfinite(change) or abs(change) > 2.+1.e-8:
        raise ValueError("Invalid log-odds correction")
    if change == 0.:
        return weight
    return (weight*math.exp(change))/(1.+weight*math.expm1(change))


def query_dose(delta: Tensor, k: int, amount: float) -> Tensor:
    """Change the query slice only, without in-place edits or support feedback."""
    if not 0. <= amount <= 2.+1.e-8 or not 0 < k < len(delta) or delta.ndim != 2:
        raise ValueError("Invalid dose request")
    if amount == 1.:
        return delta
    return torch.cat((delta[:k], delta[k:]*amount))


def _mean(loss: np.ndarray, dose: np.ndarray | float, shift: np.ndarray | float, prior: np.ndarray) -> Setting:
    cost = loss-loss.min()
    weight = prior*np.exp(-cost)
    weight = weight/weight.sum()
    return Setting(float((weight*dose).sum()), float((weight*shift).sum()))


def transfer(loss: np.ndarray, fraction: float) -> dict[str, Setting]:
    """Use one scalar estimate, never a mixture of test predictions."""
    if loss.shape != (len(STATES), len(SHIFT)) or not np.isfinite(loss).all() or not 0. < fraction <= 1.:
        raise ValueError("Need the complete paired calibration matrix")
    b, t = np.array(DOSE)[:, None], np.array(SHIFT)[None]
    pb, pt = np.array([1., 2., 1.])[:, None], np.exp(-.5*t**2)
    values = loss * fraction
    result = {"joint": _mean(values[1:], b, t, pb*pt),
              "scale": _mean(values[1:, 2:3], b, 0., pb),
              "written": _mean(values[2:3], 1., t, pt),
              "native": _mean(values[0:1], 1., t, pt)}
    return result


def policies(real: np.ndarray, placebo: np.ndarray, k: int) -> dict[str, Setting]:
    """Separate the effects of replacing only the mixer or only the query dose."""
    fraction = min(CAP, k)/k
    return {"old": Setting(), **transfer(real, fraction), "shuffle": transfer(placebo, fraction)["joint"]}


def record(
    k: int,
    fit: np.ndarray,
    hold: np.ndarray,
    options: dict[str, Setting],
    work: dict,
    losses: list[np.ndarray],
) -> dict:
    """Make an auditable, label-free certificate for one internal estimate."""
    if set(options) != set(MODES) or len(np.unique(np.r_[fit, hold])) != min(k, CAP):
        raise ValueError("Incomplete calibration panel")
    if not all(np.array_equal(a, b) for a, b in zip((fit, hold), partition(k), strict=True)):
        raise ValueError("Support order changed")
    return dict(k=k, fit=torch.as_tensor(fit), hold=torch.as_tensor(hold), work=work,
                options={name: asdict(v) for name, v in options.items()}, loss=[x.tolist() for x in losses])


def classify_losses(
    logp: np.ndarray, truth: np.ndarray, importance: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Score sealed predictions with an effective-sample-size correction."""
    if logp.shape != (len(STATES), len(SHIFT), len(truth), len(importance)):
        raise ValueError("Unexpected held-out class geometry")

    def loss(y: np.ndarray) -> np.ndarray:
        w = importance[y]
        w = w * (w.sum() / (w@w))
        return -(logp[:, :, np.arange(len(y)), y]*w).sum(2)

    return loss(truth), loss(np.random.default_rng(3127).permutation(truth))


def continuous_losses(
    predictions: np.ndarray,
    truth: np.ndarray,
    off_width: np.ndarray,
    risk: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Hold the native denominator constant across the entire calibration grid."""
    if predictions.shape != (len(STATES), len(SHIFT), len(truth)) or off_width.shape != truth.shape:
        raise ValueError("Unexpected held-out real geometry")
    scale2 = np.maximum(off_width**2+risk**2, np.finfo(np.float64).tiny)

    def loss(y: np.ndarray) -> np.ndarray:
        return (((predictions-y)**2)/scale2).sum(2)

    return loss(truth), loss(np.random.default_rng(3127).permutation(truth))
