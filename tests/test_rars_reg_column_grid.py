"""A800 tests for the diagnostic regression grid.

    python -m pytest -q tests/test_rars_reg_column_grid.py
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from report_rars_reg_column_grid import GRID, mix, summarize


# ---- The extremal controls are the exact stored arrays even at different dtypes
def test_reg_grid() -> None:
    a = np.array([1e15, 3.5, 2.], dtype=np.float32)
    b = np.array([2.e-15, .25, 8.], dtype=np.float64)
    assert mix(a, b, 0) is a
    assert mix(a, b, 100) is b
    assert mix(a, b, 25)[2] == 3.5
    with pytest.raises(ValueError):
        mix(a, b, 17)
    with pytest.raises(ValueError):
        mix(a[:-1], b, 25)


def test_reg_bound_is_across_tables() -> None:
    rows = []
    for target in (10, 90):
        for w in GRID:
            ratio = 1.+((w-target)/100.)**2
            rows.append(dict(suite="talent", protocol="paper", curve="constant", method="forecast", weight=w,
                             ratio=ratio, r2=2.-ratio, gain=100.*(1.-1./ratio), dr2=ratio-1,
                             symmetric=200.*(ratio-1)/(ratio+1), matrix=1., full_matrix=4.,
                             proposed_rmse=1., full_rmse=1., proposed_r2=1.))
    tab = pd.DataFrame(rows)
    grid, oracle = summarize(tab)
    assert grid.saving.eq(75).all()
    opt = oracle[oracle.metric.isin(["median_ratio", "mean_ratio", "r2"])]
    assert opt.weight.eq(50).all() and np.allclose(opt.median_ratio, 1.16)
    assert opt.wins.eq(2).all() and opt.ties.eq(0).all() and opt.losses.eq(0).all()
    with pytest.raises(ValueError):
        summarize(tab[tab.weight.ne(55)])
