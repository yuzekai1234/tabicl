"""A sensitivity analysis of common error and concentrated calibration risk.

Use with study_rars_reg_risk_share.py. All quantities are computed from
training calibration errors or from each individual forecast at inference.
"""

from __future__ import annotations

import numpy as np

import _rars_rei_recipe as recipe
from _rars_reg_reader import Evidence


# ---- Two marginal error scales and a continuous measure of energy concentration
def error_moments(error: np.ndarray) -> tuple[dict[str, float], dict[str, float]]:
    """Estimate risk with different sensitivities to extreme errors.

    Concentration is the Herfindahl index of squared calibration errors.
    It is zero when every residual is exactly zero.
    """
    x = np.asarray(error, dtype=np.float64)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid calibration residual")
    scale = float(np.max(np.abs(x)))
    unit = (x / scale)**2 if scale else np.zeros_like(x)
    mass = unit / unit.sum() if scale else unit
    h = float(np.sum(mass**2))
    second = float(np.mean(x*x))
    absolute = float(np.pi*.5*np.mean(np.abs(x))**2)
    blend = (1.-h)*second + h*absolute
    if not np.isfinite([second, absolute, blend]).all():
        raise ValueError("Invalid error scale")
    info = dict(h=h, effective=1./h if h else float(len(x)), maximum=float(mass.max()),
                second=second, absolute=absolute, concentration=blend)
    return {"second": second, "absolute": absolute, "concentration": blend}, info


# ---- Conditional on marginal risk proxies a and b, positive shared error is not identified
def correlated(a: np.ndarray, b: np.ndarray, mode: str) -> np.ndarray:
    """Return shallow weight for proxy variances of ICL and reader, respectively.

    The uniform alternative averages the optimal weights as shared variance
    varies from zero to the smaller marginal variance. Work with the ratio
    to the larger variance to avoid loss of accuracy near either endpoint.
    """
    a, b = np.broadcast_arrays(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
    if not np.isfinite(a).all() or not np.isfinite(b).all() or np.any(a < 0.) or np.any(b < 0.):
        raise ValueError("Expected nonnegative variances")
    larger = np.maximum(a, b)
    u = np.divide(np.minimum(a, b), larger, out=np.ones_like(larger), where=larger > 0.)
    if mode == "independent":
        side = 1./(1.+u)
    elif mode == "midpoint":
        side = 1.-.5*u
    elif mode == "parallel":
        side = 1./(1.+u*u)
    elif mode == "uniform":
        # .5 + (1-u) atanh(u)/(2u), with the two limiting values set explicitly.
        valid = (u > 0.) & (u < 1.)
        safe = np.where(valid, u, .5)
        side = np.where(valid, .5+.5*(1.-safe)*np.arctanh(safe)/safe, np.where(u == 0., 1., .5))
    else:
        raise ValueError(mode)
    return np.where(a >= b, side, 1.-side)


def rules(width: np.ndarray, read: Evidence, risks: dict[str, float]) -> dict[str, np.ndarray]:
    """Compare covariance assumptions while holding both endpoint predictions fixed."""
    if not np.isclose(read.risk**2, risks["second"], rtol=2.e-9, atol=1.e-26):
        raise ValueError("Calibration mismatch")
    raw = np.maximum(width, np.finfo(float).eps*max(read.risk, 1.))**2
    spread = read.disagreement**2
    c = (1.+128./len(read.order))**2
    cap = 1. / (1.+spread/(4.*raw))
    result = {"locked": recipe.weight(width, read)}
    for name, estimate in risks.items():
        a, b = .5*c*(raw+estimate), estimate+spread
        for kind in ("independent", "midpoint", "uniform", "parallel"):
            value = correlated(a, b, kind)
            tag = name+"_"+kind
            result[tag] = cap*value
            # Absorb the cap into b so independence gives exactly the same forecast.
            total_b = b + .25*spread*(a+b)/raw
            result[tag+"_total"] = correlated(a, total_b, kind)
            if name == "second":
                result[tag+"_native"] = cap*correlated(raw, b, kind)
    for key in ("second_independent", "second_independent_total"):
        np.testing.assert_allclose(result[key], result["locked"], rtol=1.e-11, atol=2.e-15)
    return result
