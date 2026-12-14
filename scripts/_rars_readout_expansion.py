"""Use the existing pre-refit and post-refit pooled forecasts as a conditional comparison.

See study_rars_readout_expansion.py. No new sources, test labels, query
averages, or model calls are needed. The joint representation is unchanged.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from _rars_reg_reader import Evidence


# ---- All controls share one pre-refit and one full-refit set of measurements
NAMES = ("locked", "omit", "half", "protect", "mean_only", "dispersion_only", "within", "precision",
         "loss", "contract", "hard")


def _divide(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.divide(a, b, out=np.ones_like(b), where=b > 0.)


def _optimal(early: np.ndarray, full: np.ndarray, move: np.ndarray) -> np.ndarray:
    difference = early-full
    slope = np.divide(difference, move, out=np.ones_like(move), where=move > 0.)
    return (.5+.5*slope).clip(0., 1.)


def comparison(read: Evidence, n: int) -> tuple[dict[str, Evidence], dict[str, float]]:
    """Return the evidence objects used only at the output. The writing path sees the original object."""
    k = len(read.order)
    if k != (n+3)//4 or read.prior_disagreement is None:
        raise ValueError("Missing original quarter measurements")
    p, f = read.scores[k:].cpu().numpy(), read.refit
    s0, s1 = read.prior_disagreement, read.disagreement
    if (p.shape != f.shape or p.shape != s0.shape or f.shape != s1.shape
            or min(s0.min(), s1.min()) < 0. or not np.isfinite([p, f, s0, s1]).all()):
        raise ValueError("Incompatible refit estimates")
    r = read.risk**2
    x, y = s0*s0, s1*s1
    a, b = r+x, r+y
    change = (f-p)**2
    protect = _divide(a, b).clip(0., 1.)
    policy = dict(half=np.full_like(x, .5), protect=protect, mean_only=protect, dispersion_only=protect,
                  within=protect, precision=_divide(a, a+b), loss=_optimal(a, b, change),
                  contract=_optimal(a, (1.-k/n)*r+y, change), hard=(x >= y).astype(float))
    variants = {"locked": read, "omit": replace(read, refit=p, disagreement=s0)}
    info = dict(risk=read.risk, before=float(s0.mean()), after=float(s1.mean()),
                increases=float((s1 > s0).mean()), move=float(np.sqrt(change.mean())))
    for key, g in policy.items():
        mu = np.where(g == 1., f, p + g*(f-p))
        v = (1.-g)*x+g*y
        if key != "within":
            v = v + g*(1.-g)*change
        sd = np.where(g == 1., s1, np.where(g == 0., s0, np.sqrt(v)))
        variants[key] = replace(read, refit=f if key == "dispersion_only" else mu,
                                disagreement=s1 if key == "mean_only" else sd)
        info[key] = float(g.mean())
    if tuple(variants) != NAMES:
        raise ValueError("Missing rule")
    return variants, info
