"""Matched treatment and convex-envelope tests. Run on A800 with pytest."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_reg_reader import Evidence
from _rars_reg_run import Prediction
from _rars_reg_union_audit import _pairs, _verify_bills
from predict_rars_continuous import ABLATIONS, ARMS, _record
from report_rars_reg_envelope import bracket, directions, objective


# ---- Exact errors and adversarial equality constraints
@pytest.mark.parametrize("squared", [False, True])
@pytest.mark.parametrize("k", [2, 3, 5])
def test_simplex_certificate(squared: bool, k: int) -> None:
    # Minimize the Euclidean norm under a sum constraint.
    data = np.stack([np.eye(k), 3.*np.eye(k)])
    minimum = 5./k if squared else 2./np.sqrt(k)
    low, high = bracket(data, squared)
    assert low <= minimum + 1.e-12 and high >= minimum - 1.e-12
    assert high-low < 1.e-6
    rng = np.random.default_rng(68192)
    data = rng.normal(size=(11, 6, k))
    w = rng.dirichlet(np.ones(k))
    value, grad = objective(data, w, squared)
    low, high = bracket(data, squared)
    assert low <= high <= value + 1.e-10
    assert low >= value + grad.min() - grad@w - 1.e-5
    for v in rng.dirichlet(np.ones(k), size=20):
        target, _ = objective(data, v, squared)
        assert target >= value+grad@(v-w)-1.e-11 and target >= low-1.e-11
    assert bracket(np.zeros_like(data), squared) == (0., 0.)


def test_geometric_mse_identity() -> None:
    x, y, z, _ = np.eye(4)
    truth = 2.*x + 2.*y + .25*z
    values = dict(subset=x, reader=2.*x, prior=3.*x, previous_late=y, late=1.5*x,
                  fixed=2.5*x+y+z, proposed=1.6*x)
    result = directions(truth, values)
    assert result["fixed_outside"] == .75
    assert result["proposed_outside"] == 0.
    assert result["rank_3"] == 1 and result["rank_5"] == 2
    assert np.isclose(result["energy_fraction_3"], 2./3.)
    assert np.isclose(result["energy_fraction_5"], 1./3.)
    for k in (3, 5):
        assert np.isclose(result["total"], result[f"perpendicular_{k}"]+result[f"parallel_{k}"])
    assert np.isclose(result["total"], result["fixed_outside_gain"]+result["fixed_inside_gain"])
    with pytest.raises(ValueError):
        directions(np.ones(4), values)


# ---- Reconstruct all common-weight endpoints including the stronger historical control
def test_continuous_controls_and_donor_charges() -> None:
    rng = np.random.default_rng(14)
    k, q = 24, 85
    costs = dict(omitted=dict(matmul=30), calibration=dict(matmul=20), refit=dict(matmul=90))
    read = Evidence(torch.tensor(rng.normal(size=k+q)), torch.arange(k), rng.normal(size=q),
                    rng.uniform(size=q), .35, {}, costs)
    labels = ("proposed", "previous", *ABLATIONS)
    writes = {name: Counter(matmul=i+1) for i, name in enumerate(labels)}
    state = {name: (rng.normal(size=q), rng.random(q)) for name in (*labels, "subset")}
    bills, means = {}, {}
    notes = dict(reader=costs, writes=writes, evidence="test", risk=read.risk, confidence=.98,
                 trace=[("seed", "update")], scale=[(.1, .2)])
    base = dict(icl=182, decoder=100, col=20, row=15)
    _record(means, bills, state, base, writes, read, notes, True)
    assert set(means) == set(ARMS)
    pred = Prediction(np.arange(k), means, bills, [4], notes)
    _verify_bills(pred)
    details = _pairs(read, pred)
    assert details["alpha0"] != details["alpha1"]
    assert bills["matched"]["extra_icl"] == bills["fixed"]["extra_icl"] == 282
    assert "extra_icl" not in bills["proposed"] and "extra_icl" not in bills["late"]
    assert bills["write"]["reader"] == 50 and bills["late"]["reader"] == 140
    only, expense = {}, {}
    _record(only, expense, {"proposed": state["proposed"]}, base, writes, read, {}, False)
    assert set(only) == {"proposed"} and np.array_equal(only["proposed"], means["proposed"])
    assert expense["proposed"] == bills["proposed"]
    bills["fixed"].pop("extra_icl")
    with pytest.raises(ValueError, match="Unbilled donor"):
        _verify_bills(pred)
    means["fixed"] = means["proposed"]
    with pytest.raises(ValueError, match="Different evidence"):
        _pairs(read, pred)
