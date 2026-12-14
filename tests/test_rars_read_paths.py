"""A800. python -m pytest tests/test_rars_read_paths.py"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from report_rars_read_paths import DOSES, _decompose, _effects, _scale, _statistics, _switch


# ---- Known two-player effects and a common unit for all four corners
def test_rars_two_orders() -> None:
    x = np.array([12., 9., 4.])
    write, out, interaction = np.array([1., 2., 3.]), np.array([3., -1., 0.]), np.array([0., -2., 1.])
    y = _decompose(x, x+write, x+out, x+write+out+interaction)
    np.testing.assert_array_equal(y["interaction"], interaction)
    np.testing.assert_array_equal(y["output"], out+.5*interaction)
    np.testing.assert_array_equal(y["write"], write+.5*interaction)
    np.testing.assert_array_equal(y["total"], write+out+interaction)


@pytest.mark.parametrize("metric", ["acc", "rmse", "auc", "logloss", "r2"])
def test_rars_use_fixed_weight_donor(metric: str) -> None:
    reg = metric in ("rmse", "r2")
    df = pd.DataFrame(index=["x", "y"])
    for i, w in enumerate(DOSES):
        df[f"p{w}_late"] = np.array([1., 2.])*(10.-i)
        for j, o in enumerate(DOSES):
            name = f"p{w}_"+("fixed" if reg else "proposed") if w == o else f"w{w}_o{o}"
            df[name] = np.array([1., 2.])*(10.-i-2*j)
        if reg:
            df[f"p{w}_proposed"] = -999.
    last = _effects(df, metric, {})[2]
    full = _switch(df, metric, {})[-1]
    sign = {"acc": -100., "rmse": 10., "auc": -1., "r2": -1., "logloss": 1.}[metric]
    unit = np.ones(2) if reg and metric == "rmse" else np.array([1., 2.])
    np.testing.assert_allclose(last.write, 2.*sign*unit)
    np.testing.assert_allclose(last.output, 4.*sign*unit)
    np.testing.assert_allclose(last.interaction, 0.)
    np.testing.assert_allclose(full.gain, 50. if metric == "rmse" else 4.*sign*unit)


def test_rars_reject_undefined_effects() -> None:
    with pytest.raises(ValueError):
        _scale("rmse", np.array([0., 1.]))
    with pytest.raises(ValueError):
        _decompose(*[np.array([np.nan])]*4)
    with pytest.raises(ValueError):
        _decompose(*[np.array([])]*4)


def test_rars_table_resampling() -> None:
    stat = _statistics(np.array([-2., 0., 1.]), np.array([[0, 0, 0], [1, 2, 2]]))
    assert (stat["wins"], stat["ties"], stat["losses"]) == (1, 1, 1)
    assert stat["leave_min"] == -1. and stat["leave_max"] == .5
