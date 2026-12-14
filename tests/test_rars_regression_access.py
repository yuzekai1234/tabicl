"""Check nested read budgets and information boundaries on A800.

    python -m pytest -q tests/test_rars_regression_access.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_reg_data import Table, Task, digest_ids, seed_for
from _rars_reg_model import Frozen, select_rows
from compare_rars_regression import quarter
from report_rars_regression import _reader_costs
from study_rars_reg_access import ACCESS, limit_table, read_access, trial, visible_rows


def _example(n: int = 325) -> Table:
    rng = np.random.default_rng(44)
    x, z = rng.normal(size=(2, n + 13))
    y = (x * z + (z > 0))[:n]
    z[::7] = np.nan
    t = pd.DataFrame({"x": x, "z": z, "a": pd.Categorical(rng.choice(list("abc"), len(x)))})
    return Table(t.iloc[:n].copy(), y, t.iloc[n:].copy())


# ---- Conditionally on the common selected rows, excluded features and targets have no path
@pytest.mark.parametrize("n", [323, 324, 325, 326])
def test_visible_sets_are_nested(n):
    table = _example(n)
    sel = select_rows(table.y, (n + 3) // 4, 17)
    previous = sel
    for pct in ACCESS:
        limited, local, rows = limit_table(table, sel, 17, pct)
        assert len(rows) == (n * pct + 99) // 100
        assert np.isin(previous, rows).all() and np.all(np.diff(rows) > 0)
        np.testing.assert_array_equal(rows[local], sel)
        np.testing.assert_array_equal(table.y[sel], limited.y[local])
        previous = rows
    np.testing.assert_array_equal(rows, np.arange(n))
    with pytest.raises(ValueError):
        visible_rows(n, sel[::-1], 17, 50)


def test_omitted_rows_are_removed_before_reading():
    table = _example()
    ids = select_rows(table.y, 82, 42)
    a, local, rows = limit_table(table, ids, 42, 50)
    x, y = table.x.copy(), table.y.copy()
    unseen = np.setdiff1d(np.arange(len(y)), rows)
    x.iloc[unseen, 0] = 1e10
    y[unseen] += 1e10
    b, new, kept = limit_table(Table(x, y, table.query), ids, 42, 50)
    np.testing.assert_array_equal(new, local)
    np.testing.assert_array_equal(kept, rows)
    pd.testing.assert_frame_equal(a.x, b.x)
    np.testing.assert_array_equal(a.y, b.y)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="A800 required")
def test_two_disjoint_sources_and_calibration(monkeypatch):
    import study_rars_reg_access as module

    table = _example()
    ids = select_rows(table.y, 82, 80)
    orig = module.evaluate_sources
    calls = []

    def track(data, train, probe, seed, device):
        assert len(np.intersect1d(train, probe)) == 0
        calls.append((train, probe))
        return orig(data, train, probe, seed, device)

    monkeypatch.setattr(module, "evaluate_sources", track)
    sets = []
    for pct in ACCESS:
        limited, local, rows = limit_table(table, ids, 80, pct)
        read = read_access(limited, local, 80)
        assert len(calls) == 3 and len(read.weights) == 22
        assert np.isclose(sum(read.weights.values()), 1.)
        train, probe = calls[-1]
        np.testing.assert_array_equal(train, np.arange(len(rows)))
        assert not len(probe)
        sets.append([(rows[train], rows[probe]) for train, probe in calls[:2]])
        calls.clear()
        held = read.order.tensor_split(2)[0].cpu().numpy()
        y = limited.y.copy()
        y[local[held]] += 20.
        alternative = read_access(Table(limited.x, y, limited.query), local, 80)
        torch.testing.assert_close(read.scores[held], alternative.scores[held], rtol=1e-10, atol=1e-10)
        calls.clear()
    for small, large in zip(sets, sets[1:]):
        for (t1, r1), (t2, r2) in zip(small, large, strict=True):
            np.testing.assert_array_equal(r1, r2)
            assert np.isin(t1, t2).all()
            assert not np.isin(np.setdiff1d(t2, t1), ids).any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="A800 required")
def test_exact_truncation_and_charges_for_all_access_budgets():
    table = _example()
    engine = Frozen()
    task = Task("tune", "example", "val", len(table.y))
    seed = seed_for(task.name, task.split, 17)
    original = dict(quarter(engine, table, task, "17", ["single", "paper"]))
    for pct in ACCESS:
        for key, result in trial(engine, table, task, "17", ["single", "paper"], access=pct):
            expected = visible_rows(len(table.y), original[key].ids, seed, pct)
            np.testing.assert_array_equal(result.ids, original[key].ids)
            np.testing.assert_array_equal(result.means["subset"], original[key].means["subset"])
            assert result.bills["subset"] == original[key].bills["subset"]
            assert result.diagnostics["visible"] == len(expected)
            assert result.diagnostics["visible_sha"] == digest_ids(expected)
            bill = _reader_costs(result, "ours")
            assert bill["matmul"] == result.bills["ours"]["reader"] + result.bills["ours"]["write"]
            assert bill["boost_hist_proxy"] > _reader_costs(result, "no_refit")["boost_hist_proxy"] > 0
