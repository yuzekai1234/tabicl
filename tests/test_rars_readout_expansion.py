"""Check conditional readout controls, frozen endpoints and stability on A800.

    python -m pytest -q tests/test_rars_readout_expansion.py
"""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_readout_expansion import _optimal, comparison
from _rars_reg_reader import Evidence


# ---- Verify the predicted optimum against an exhaustive finite grid
def test_conditional_quadratic() -> None:
    rng = np.random.default_rng(433)
    a, b, move = rng.random((3, 43))
    coef = _optimal(a, b, move)
    best = a + coef*(b-a) - coef*(1.-coef)*move
    for g in np.linspace(0., 1., 101):
        assert np.all(best <= (1.-g)*a + g*b - g*(1.-g)*move + 1.e-14)


def test_output_only() -> None:
    spread = np.array([0., 1., 2., 3.])
    p = np.array([1., -5., 10., 5.])
    f = np.array([-2., 5., 8., 5.])
    r = Evidence(torch.from_numpy(np.r_[np.zeros(5), p]), torch.arange(5), f, spread, 1., {}, {}, spread[::-1])
    out, _ = comparison(r, 18)
    assert out["locked"] is r
    assert np.array_equal(out["omit"].refit, p)
    for trial in out.values():
        assert trial.scores is r.scores
        assert np.isfinite(trial.disagreement).all()
    assert np.array_equal(out["protect"].refit[:2], f[:2])
    assert np.array_equal(out["protect"].disagreement[:2], spread[:2])
    assert out["mean_only"].disagreement is spread
    assert out["dispersion_only"].refit is f
    for g in (out["half"], out["protect"]):
        assert np.all(g.refit >= np.minimum(p, f)) and np.all(g.refit <= np.maximum(p, f))
    check = replace(r, refit=f.copy(), disagreement=spread.copy())
    check.refit[-1], check.disagreement[-1] = 101., 500.
    other, _ = comparison(check, 18)
    for name, value in out.items():
        assert np.array_equal(value.refit[:-1], other[name].refit[:-1])
        assert np.array_equal(value.disagreement[:-1], other[name].disagreement[:-1])
    with pytest.raises(ValueError):
        comparison(replace(r, prior_disagreement=None), 18)
