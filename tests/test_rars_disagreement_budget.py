"""A800 validation for fold identity and bounded continuous corrections.

    python -m pytest -q tests/test_rars_disagreement_budget.py
"""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_disagreement_budget import calibration, rules
from _rars_reg_reader import Evidence
from _rars_rei_recipe import combine, weight


# ---- No query should change another prediction or the support calibration
@pytest.mark.parametrize("noise", [0., 1.e-7, .5, 17.])
def test_disagreement_calibration(noise: float) -> None:
    rng = np.random.default_rng(433)
    k, q = 25, 15
    z = rng.standard_normal((k+q, 4))
    coeff = rng.dirichlet([2.]*4, size=3)
    order = rng.permutation(k)
    center, spread = np.empty(k+q), np.empty(k+q)
    for idx, w in zip((*np.array_split(order, 2), slice(k, None)), coeff, strict=True):
        center[idx] = z[idx] @ w
        spread[idx] = np.sqrt(((z[idx]-center[idx, None])**2) @ w)
    target = center[:k] + noise*rng.standard_normal(k)
    risk = np.sqrt(np.mean((target-center[:k])**2))
    read = Evidence(torch.from_numpy(center), torch.from_numpy(order), center[k:], spread[k:], risk, {}, {})
    fit = calibration(target, read, z, coeff)
    np.testing.assert_allclose(fit["spread2"], np.mean(np.square(spread[:k])))
    np.testing.assert_allclose(fit["eta"]*(risk**2+np.mean(spread[:k]**2)), risk**2)
    z[k:] += 30.
    coeff[2] = 0.
    assert fit == calibration(target, read, z, coeff)
    p, width = rng.standard_normal(q), rng.uniform(.01, 2., q)
    variant = rules(p, width, read, fit)
    assert np.array_equal(variant["locked"], weight(width, read))
    for name in ("smooth", "project"):
        estimate = combine(p, variant[name], read)
        assert np.max(np.abs(estimate-read.refit)) <= risk+1.e-12
    if not noise:
        assert np.all(variant["moment"] == 1.)
    changed = replace(read, refit=read.refit.copy(), disagreement=read.disagreement.copy())
    changed.refit[-1], changed.disagreement[-1] = 12., 500.
    extra = rules(p, width, changed, fit)
    assert all(np.array_equal(a[:-1], extra[name][:-1]) for name, a in variant.items())
    with pytest.raises((AssertionError, ValueError)):
        calibration(target, read, z, coeff[[1, 0, 2]])


def test_zero_residual_and_disagreement() -> None:
    read = Evidence(torch.zeros(10).double(), torch.arange(8), np.ones(2), np.zeros(2), 0., {}, {})
    fit = calibration(np.zeros(8), read, np.zeros((10, 2)), np.full((3, 2), .5))
    values = rules(np.zeros(2), np.zeros(2), read, fit)
    assert all(np.array_equal(w, np.ones(2)) for w in values.values())
