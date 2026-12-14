"""Training-only heteroscedastic risk estimates for a conditional readout.

Called by study_rars_uncertainty.py --risk pooled. This code never alters
a model input. The same query weights are used in each write-on/off pair.
"""

from __future__ import annotations

import numpy as np

import _rars_rei_recipe as recipe
from _rars_reg_reader import Evidence


# ---- Estimate a between-group variance from the support, including the adjustment for unequal sizes
def local_risk(x: np.ndarray, error: np.ndarray, absolute: bool = False) -> tuple[np.ndarray, float]:
    """Return query risks and pooled shrinkage, indexed through training ranks only.

    Parameters
    ----------
    x : ndarray
        A scalar score on support first, then queries.
    error : ndarray
        One cross-fitted residual per support. Contains no query targets.
    absolute : bool
        Estimate within-bin absolute error instead of squared error.
        In both cases restore the global training mean squared error.
    """
    n = len(error)
    if x.ndim != 1 or error.ndim != 1 or n < 2 or len(x) <= n:
        raise ValueError("Invalid risk design")
    base = np.mean(error**2)
    if not base:
        return np.zeros(len(x)-n), 0.
    z = np.sort(x[:n])
    midpoint = (np.searchsorted(z, x) + np.searchsorted(z, x, side="right"))/(2.*n)
    size = int(np.ceil(np.cbrt(n)))
    ids = np.minimum(np.floor(size*midpoint).astype(int), size-1)
    value = np.abs(error) if absolute else error**2
    value = value/value.mean()
    count = np.bincount(ids[:n], minlength=size).astype(float)
    groups = (count > 0).sum()
    if not 1 < groups < n:
        return np.full(len(x)-n, base), 0.
    avg = np.bincount(ids[:n], weights=value, minlength=size) / count.clip(min=1.)
    within = ((value-avg[ids[:n]])**2).sum()/(n-groups)
    excess = (count*(avg-1.)**2).sum() - (groups-1)*within
    between = max(0., excess)/(n - count.dot(count)/n)
    support = count*between
    reliability = support/(support+within).clip(min=np.finfo(float).tiny)
    estimate = 1. + reliability*(avg-1.)
    if absolute:
        estimate = estimate**2
    estimate /= count.dot(estimate)/n
    # Empty groups, possible if many exact ties are present, receive the global estimate.
    estimate[count == 0] = 1.
    return estimate[ids[n:]]*base, float(count.dot(reliability)/n)


def risks(
    signals: dict[str, np.ndarray], error: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Evaluate location, robust center, model spread, and their equally weighted average."""
    variants, diagnostics = {}, {}
    for suffix, absolute in (("mse", False), ("abs", True)):
        for name, x in signals.items():
            key = name + "_" + suffix
            variants[key], diagnostics["strength_"+key] = local_risk(x, error, absolute)
        variants["average_"+suffix] = np.mean([variants[name+"_"+suffix] for name in signals], axis=0)
    return variants, diagnostics


def weights(width: np.ndarray, read: Evidence, scales: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Use conditional MSE where the fixed recipe used one marginal value."""
    k, risk, u = len(read.order), read.risk, read.disagreement
    width2 = np.maximum(width, np.finfo(float).eps * max(risk, 1.))**2
    extra = u**2
    cap = 1./(1.+extra/(4.*width2))
    scale = (1.+128./k)**2
    out = {"locked": recipe.weight(width, read)}
    for key, r2 in scales.items():
        out[key] = cap / (1. + (r2+extra)/(.5*(width2+r2)*scale))
        out[key+"_frozen"] = cap / (1. + (r2+extra)/(.5*(width2+risk**2)*scale))
    return out
