"""Canonical filtering, clipping and label-independent column conversion."""

import numpy as np
import pandas as pd
import pytest
import torch

from tabicl._sklearn.preprocessing import PreprocessingPipeline, TransformToNumerical, UniqueFeatureFilter
from tabicl.selective._device_table import ColumnCodes, DeviceScale


@pytest.mark.parametrize("kind", ["mixed", "numeric", "boolean", "category", "object", "array"])
def test_category_order_missing_values_and_fallback(kind):
    x = pd.DataFrame({
        "b": [3., 2., np.nan, 1., 5.], "constant": [np.nan] * 5, "z": ["bb", "aa", "bb", "d", "new"],
        "a": [True, True, False, False, True],
    })
    if kind == "numeric":
        x = x[["b", "constant"]]
    elif kind == "boolean":
        x = x[["a"]]
    elif kind == "category":
        x["z"] = pd.Categorical(x.z, ordered=True)
    elif kind == "object":
        x["z"] = x.z.astype(object)
        x.loc[2, "z"] = None
    elif kind == "array":
        x = x[["b", "constant"]].to_numpy()
    ref = TransformToNumerical()
    encoder = ColumnCodes(True)
    first = encoder.fit_transform(x[:4])
    np.testing.assert_allclose(first, ref.fit_transform(x[:4]))
    np.testing.assert_allclose(encoder.transform(x), ref.transform(x))
    assert (encoder.fallback is not None) == (kind in ("object", "array"))


def test_unseen_declared_missing_and_reordered_categories():
    x = pd.DataFrame({"c": pd.Categorical(["a", "z", "c", None], categories=["z", "q", "c", "a"], ordered=True)})
    q = pd.DataFrame({"c": pd.Categorical(["z", "q", None, "a", "b"], categories=["q", "b", "a", "c", "z"])})
    code = ColumnCodes(True)
    ref = TransformToNumerical()
    np.testing.assert_array_equal(code.fit_transform(x), ref.fit_transform(x))
    np.testing.assert_array_equal(code.transform(q), ref.transform(q))
    assert code.fallback is None
    assert code.transform(q)[1, 0] == -1


@pytest.mark.parametrize("n", [1, 2, 17, 1524])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_two_stage_clipping_without_query_statistics(n, dtype):
    rng = np.random.default_rng(33)
    x = rng.standard_normal((n, 5)).astype(dtype)
    x[:, 1] = 4.
    x[-1, 2:] = -160.
    q = rng.standard_normal((14, 5)).astype(dtype)
    f = UniqueFeatureFilter()
    pipe = PreprocessingPipeline(normalization_method="none")
    train = pipe.fit_transform(f.fit_transform(x))
    test = pipe.transform(f.transform(q))
    op, actual = DeviceScale.fit(x, 4., torch.device("cpu"))
    torch.testing.assert_close(actual, torch.tensor(train).float(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(op.transform(q), torch.tensor(test).float(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(op.transform(q)[[4]], op.transform(q[[4]]))
    assert op.keep.numel() == train.shape[1]


def test_all_constant_finite_and_invalid():
    x = np.ones((5, 6))
    op, rows = DeviceScale.fit(x, 4., torch.device("cpu"))
    assert rows.shape == (5, 1) and not rows.count_nonzero()
    with pytest.raises(ValueError):
        DeviceScale.fit(x * np.nan, 4., torch.device("cpu"))
    with pytest.raises(ValueError):
        op.transform(x[:, :1])
