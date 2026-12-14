"""A800 checks for exact feature matching and split integrity.

Run from the checkout with python -m pytest tests/test_rars_regression_audit.py.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_reg_data import Table
from audit_rars_regression import repeated
from check_rars_train_signals import _affine, _lookup


# ---- Row equality concerns observable features only
def test_feature_repeats_do_not_use_labels_or_query_peers():
    x = pd.DataFrame({
        "a": [0., 1., 3., 2., np.nan],
        "b": pd.Categorical(["x", "c", "c", "v", None]),
    })
    q = pd.DataFrame({
        "a": [-0., 1., 3., 2., np.nan, 0., 1.],
        "b": pd.Categorical(["x", "x", "c", "v", None, "y", "x"]),
    })
    expected = np.array([True, False, True, True, True, False, False])
    for y in (np.zeros(len(x)), np.arange(len(x), dtype=float)):
        np.testing.assert_array_equal(repeated(Table(x, y, q)), expected)
        np.testing.assert_array_equal(repeated(Table(x.iloc[::-1], y, q.iloc[::-1])), expected[::-1])


@pytest.mark.parametrize("width", [1, 7, 128, 1024])
def test_feature_repeats_match_exact_row_tuples(width):
    rng = np.random.default_rng(73)
    x = rng.integers(-2, 3, size=(128, width))
    q = rng.integers(-2, 3, size=(40, width))
    q[:16] = x[:16]
    q[16] = q[0]
    keys = set(map(tuple, x))
    expected = np.array([tuple(row) in keys for row in q])
    table = Table(pd.DataFrame(x), np.zeros(len(x)), pd.DataFrame(q))
    np.testing.assert_array_equal(repeated(table), expected)


# ---- Exploratory probes are scored only on designated training rows
def test_affine_probe_and_missing_features():
    x = np.arange(24.).reshape(12, 2)
    x[:, 1] = np.nan
    ids = np.array([1, 2, 8, 10])
    exact = _affine(x, 3. + 4. * x[:, 0], ids)
    assert max(exact.values()) < 1.e-12
    unknown = _affine(x[:, :0], x[:, 0], ids)
    assert unknown["joint"] == unknown["single"] > 0.
    with pytest.raises(ValueError, match="Undefined training scale"):
        _affine(x, np.ones(len(x)), ids)


def test_lookup_selection_uses_omitted_rows_and_fallback():
    x = pd.DataFrame({"uid": np.arange(8), "category": pd.Categorical(list("aabbcabc"))})
    ids = np.array([4, 5, 6, 7])
    y = np.array([1., 1., 9., 9., 5., 1., 9., 5.])
    # 'c' is absent from the fitting set and therefore gets the global mean of 5.
    assert _lookup(x, y, ids) == dict(lookup=0., coverage=.5, lookup_col=1, levels=3, targets=3, ambiguous=0)
    y[ids] = [6., 9., 1., 4.]
    obs = _lookup(x, y, ids)
    assert obs["lookup_col"] == 1
    assert obs["levels"] == 3 and obs["targets"] == 4 and obs["ambiguous"] == 3
    assert obs["coverage"] == .5
    assert obs["lookup"] == pytest.approx(np.sqrt(32.5) / y[ids].std())
    x.loc[[0, 1, 5], "category"] = np.nan
    assert _lookup(x, y, ids) == obs
