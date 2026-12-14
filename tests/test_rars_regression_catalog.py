"""A800 checks of the separate TALENT catalogue extension.

    python -m pytest tests/test_rars_regression_catalog.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_reg_data import Task
from replay_rars_regression import mask_outcomes
import report_rars_catalog as catalog
from report_rars_regression import _export
from run_rars_catalog import PARTS, jobs


# ---- A table can occur in both releases with different task types
def test_groups_only_use_training_targets():
    inventory = pd.DataFrame(dict(
        dataset=["shared", "extra", "two", "older", "paper"],
        n=[50, 30, 200, 10, 1000],
        paper=[True, False, False, False, True],
        catalog=[True, True, True, True, False],
        filtered=[True, False, True, True, False],
        train_levels=[2, 3, 2, 5, 100],
    ))
    groups = catalog._cohorts(inventory)
    assert [x.name for x in jobs(inventory, True)] == ["shared"]
    assert [x.name for x in jobs(inventory, False)] == ["two", "extra", "older"]
    assert list(inventory[groups["extra_multi"]].dataset) == ["extra", "older"]
    assert list(inventory[groups["extra_binary"]].dataset) == ["two"]
    assert not (groups["extra_multi"] & groups["extra_binary"]).any()
    assert (groups["extra_multi"] | groups["extra_binary"]).equals(groups["extra"])
    assert PARTS == ("reference", "17", "71", "209")


def test_old_training_input_requires_identical_files(monkeypatch, tmp_path):
    monkeypatch.setattr(catalog, "PAPER_DATA", tmp_path / "new")
    monkeypatch.setattr(catalog, "TALENT", tmp_path / "old")
    for folder in (catalog.PAPER_DATA, catalog.TALENT):
        root = folder / "task"
        root.mkdir(parents=True)
        np.save(root / "N_train.npy", np.arange(6)[:, None])
        np.save(root / "N_test.npy", np.arange(2)[:, None])
        np.save(root / "y_train.npy", np.arange(6) % 3)
    registry = pd.DataFrame([dict(dataset="task", catalog=True, paper=True, n=6)])
    with mask_outcomes(Task("talent", "task", "test", 6)):
        data, hashes = catalog._inputs(registry)
        assert data.train_levels.tolist() == [3]
        assert set(hashes.file) == {"N_train.npy", "N_test.npy", "y_train.npy"}
        np.save(catalog.TALENT / "task/N_test.npy", np.arange(2)[::-1, None])
        with pytest.raises(ValueError, match="Different task/N_test"):
            catalog._inputs(registry)


# ---- No score without exactly the same version, file inventory and rows
def test_blind_inventory_must_be_identical(tmp_path):
    dest = tmp_path / "blind"
    meta = dict(dataset="both")
    inputs = dict(files=pd.DataFrame([dict(name="table", part="17", n=40)]))
    _export(dest, inputs, meta)
    catalog._compare(dest, meta, inputs)
    with pytest.raises(ValueError, match="Different blind run"):
        catalog._compare(dest, dict(dataset="other"), inputs)
    inputs["files"].loc[0, "n"] = 39
    with pytest.raises(AssertionError):
        catalog._compare(dest, meta, inputs)


@pytest.mark.parametrize("column", ["rmse", "support_sha", "matrix", "trial"])
def test_old_score_mismatch_is_not_silently_pooled(column):
    original = pd.DataFrame([dict(suite="talent", name="task", split="test", protocol="paper", trial="17",
                                  method="ours", data_sha="proof", support_sha="ids", n=20, q=6, d=2, k=5,
                                  views=4, matrix=123, extended=130, stress=140, mae=.5, rmse=.6, r2=.64, nrmse=.6)])
    altered = original.copy()
    catalog._paired_scores(original, altered)
    with pytest.raises(ValueError, match="Duplicate"):
        catalog._paired_scores(original, pd.concat([original, altered]))
    altered.loc[0, column] = dict(rmse=.600000000000001, support_sha="ids2", matrix=122, trial="71")[column]
    with pytest.raises(AssertionError):
        catalog._paired_scores(original, altered)
