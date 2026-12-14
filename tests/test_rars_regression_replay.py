"""Check masking and sampling logic used by the standalone replay on A800.

    python -m pytest tests/test_rars_regression_replay.py
"""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import _rars_reg_data as data
from _rars_reg_data import TARGET, Task
from check_rars_reg_precision import CUTOFF, TRACE, _bounds, _trace, validate_trace
from replay_rars_regression import _difference, _native, mask_outcomes


# ---- Test only in-memory copies
def test_openml_mask_does_not_change_training(monkeypatch):
    frame = pd.DataFrame({"x": np.arange(9), TARGET: np.arange(9)})
    train = np.array([1, 2, 4, 5, 7, 8])
    test = np.array([0, 3, 6])
    monkeypatch.setattr(pd, "read_parquet", lambda path: frame.copy())
    monkeypatch.setattr("replay_rars_regression._arena_indices", lambda *args: (train, test))
    with mask_outcomes(Task("tabarena", "example", "r0f0", len(frame))):
        masked = pd.read_parquet("example")
        assert masked[TARGET].iloc[test].isna().all()
        np.testing.assert_array_equal(masked[TARGET].iloc[train], train)
        np.testing.assert_array_equal(masked.x, frame.x)
    pd.testing.assert_frame_equal(pd.read_parquet("example"), frame)


@pytest.mark.parametrize("name", ["y_test.npy", "y_val.npy"])
def test_access_denied_before_array_load(name, tmp_path):
    task = Task("talent", "example", "test", 7)
    train = np.arange(7)
    np.save(tmp_path / "y_train.npy", train)
    with mask_outcomes(task):
        np.testing.assert_array_equal(np.load(tmp_path / "y_train.npy"), train)
        with pytest.raises(ValueError, match="Evaluation labels"):
            np.load(tmp_path / name)
        with pytest.raises(ValueError, match="unavailable"):
            data.outcomes(task)


# ---- The discrepancy is a comparison of two predictions, without labels for any query
def test_comparison_uses_train_standard_deviation():
    s = _difference(np.array([1., 7.]), np.array([1., 3.]), np.array([2., 6.]))
    assert s["max_abs"] == 4 and s["scaled_max"] == 2 and s["scaled_rms"] == pytest.approx(np.sqrt(2.))
    with pytest.raises(ValueError, match="shapes"):
        _difference(np.ones(3), np.ones(2), np.ones(5))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="A800 required")
def test_native_comparison_on_real_development_table():
    from _rars_reg_model import Frozen, select_rows, views

    task = data.tasks("tune")[-1]
    with mask_outcomes(task):
        table, _ = data.inputs(task)
        ids = select_rows(table.y, (len(table.y) + 3) // 4, 17)
        estimate, actual = _native(table, ids, 32)
    engine = Frozen()
    pred = [engine.encode(v).predict() for v in views(table, ids, count=32)]
    assert actual == len(pred)
    diff = _difference(estimate, np.mean(pred, axis=0), table.y[ids])
    assert diff["scaled_rms"] < 1e-4


# ---- These comparisons bound single matched calls, before averaging support draws
def test_bounds_reconcile_and_require_all_large_discrepancies():
    key = dict(suite="talent", name="sample", split="test", protocol="paper")
    calls = pd.DataFrame([dict(**key, method="full", trial="reference", train_sd=100., scaled_rms=CUTOFF),
                          dict(**key, method="subset", trial="17", train_sd=10., scaled_rms=.02)])
    scores = pd.DataFrame([dict(**key, method=m, trial=trial, rmse=r)
                           for m, trial, r in (("full", "reference", .9), ("subset", "17", 1.1),
                                               ("ours", "17", 1.), ("ours", "71", 5.))])
    report = SimpleNamespace(scores=scores)
    data = _bounds(calls, scores)
    np.testing.assert_allclose(data.rmse_bound, [.01, .2])
    np.testing.assert_allclose(data.margin, [-.1, .1])
    assert data.resolved.tolist() == [True, False]
    assert data.inspect.tolist() == [False, True]
    data[TRACE] = np.nan
    with pytest.raises(ValueError, match="Incomplete trace"):
        validate_trace(data, calls, report)
    data.loc[1, TRACE] = 0.
    data.loc[1, "public_rms"] = .02
    validate_trace(data, calls, report)
    data.loc[0, "target_max"] = 0.
    with pytest.raises(ValueError, match="Unexpected replay"):
        validate_trace(data, calls, report)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="A800 required")
def test_only_repeating_column_embeddings_keeps_original_output_reproducible():
    from _rars_reg_model import Frozen, select_rows, views

    task = data.tasks("tune")[-1]
    with mask_outcomes(task):
        table, _ = data.inputs(task)
        ids = select_rows(table.y, (len(table.y) + 3) // 4, 17)
        engine = Frozen()
        normal = np.mean([engine.encode(v).predict() for v in views(table, ids, count=2)], axis=0)
        trace = _trace(table, ids, 2, normal)
        assert set(trace) == set(TRACE)
        assert trace["archive_rms"] == 0.
        assert trace["head_rms"] < 1.e-5
        assert trace["expanded_rms"] < 1.e-4
        np.testing.assert_array_equal(normal, np.mean([engine.encode(v).predict() for v in views(table, ids, 2)], 0))
