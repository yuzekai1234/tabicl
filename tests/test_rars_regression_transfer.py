"""Verify the matched classification-regression study on A800.

    python -m pytest tests/test_rars_regression_transfer.py
"""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from report_rars_transfer import _correct, _existing, _reduce
from run_rars_transfer import ordered_rows


# ---- Draw independently of all evaluation data
def test_real_rows_replicate_binary_policy():
    labels = np.r_[np.zeros(100), np.ones(23)]
    ids = ordered_rows(labels, 17, device="cpu")
    assert len(ids) == len(np.unique(ids)) == 31
    assert len(np.unique(labels[ids])) == 2
    np.testing.assert_array_equal(ids, ordered_rows(4 * labels - 2, 17, device="cpu"))
    with pytest.raises(ValueError, match="Two finite"):
        ordered_rows(np.arange(50), 17, device="cpu")


def test_different_label_values_and_exact_midpoint():
    pred = np.array([-20., .5, .51, 10.])
    y = np.array([-3., -3., 4., 4.])
    assert _correct(pred, y, np.array([-3., 4.])) == 4
    with pytest.raises(ValueError, match="Invalid levels"):
        _correct(pred, y, np.array([-2., 4.]))
    with pytest.raises(ValueError, match="Invalid binary"):
        _correct(pred[:-1], y, np.array([-3., 4.]))


# ---- The recorded SHA of the full ordered support is mandatory on both sides
@pytest.mark.parametrize("arm", ["ours", "subset"])
def test_exact_cross_task_support_required(arm):
    row = SimpleNamespace(dataset="sample", trial="71", n=96, k=24, q=20, support_sha="original")
    records = {("sample", arm, 71): dict(n=96, k=24, q=20, assigned="original", acc=.7, neural=90, aux=10)}
    assert _existing(records, row, arm) == dict(correct=14, matrix=100)
    row.support_sha = "permutation"
    with pytest.raises(ValueError, match="Different ordered"):
        _existing(records, row, arm)


def test_integer_count_prevents_false_accuracy_wins():
    frame = pd.DataFrame(dict(dataset=["example"] * 3, trial=["17", "71", "209"], q=[11] * 3,
                              reg_ours_correct=[2, 4, 9], reg_subset_correct=[8, 1, 6]))
    table = _reduce(frame)
    assert table.reg_ours_acc[0] == table.reg_subset_acc[0] == 15 / 33
    with pytest.raises(ValueError, match="Duplicate"):
        _reduce(pd.concat([frame, frame]))
    with pytest.raises(ValueError, match="Incomplete"):
        _reduce(frame.assign(q=[11, 11, 12]))
