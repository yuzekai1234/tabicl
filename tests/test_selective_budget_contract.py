"""A800: python -m pytest tests/test_selective_budget_contract.py."""

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import study_selective_budget_contract as budget


def _data() -> pd.DataFrame:
    return pd.DataFrame([
        dict(dataset=f"t{i}", variant=variant, mode=mode, n=401, k=101, q=20, assigned="ordered",
             updates=0 if mode == "chunks" else 12 * 101, queries=12 * 20, cache=20,
             auc=.71 + .001 * (mode == "chunks"), logloss=.5, sha="a" * 64,
             maximum=.0002, p99=.0001, mean=.00002, flipped=0.)
        for i in range(8) for variant in budget.POINTS for mode in budget.READS
    ])


def test_reference_point_registration():
    with patch.dict(budget.study.TERMS, dict.fromkeys(budget.readers.POINTS)):
        for tag in budget.POINTS.values():
            model = budget.readers._estimator(None, tag + "25", 401, 17)
            assert model.active_rows == 101 and not model.cache and model.sample_seed == 17


def test_paired_scores_and_batches():
    raw = _data()
    paired, result = budget._verify(raw)
    assert (result.tasks == 8).all()
    np.testing.assert_allclose(paired[paired["mode"] == "chunks"].d_auc, .1)
    for size in [3, 4, 27, 128]:
        for parts in [1, 3]:
            ids = np.arange(size)
            slices = [ids[sl] for sl in budget._buckets(size, parts)]
            assert min(map(len, slices)) > 0
            np.testing.assert_array_equal(np.concatenate(slices), ids)
    with pytest.raises(ValueError):
        budget._buckets(2, 3)


@pytest.mark.parametrize("key,value", [
    ("assigned", "different"), ("q", 21), ("updates", 11), ("queries", 241),
    ("sha", "bad"), ("mode", "random"), ("auc", np.inf),
])
def test_reject_incompatible(key, value):
    z = _data()
    z.loc[2, key] = value
    with pytest.raises(ValueError):
        budget._verify(z)


def test_compare_probabilities():
    p = np.array([[.7, .3], [.5, .5]])
    out = budget._difference(p, p[:, ::-1])
    assert out["maximum"] == pytest.approx(.4) and out["flipped"] == .5
    for wrong in [p[:-1], -p, p * np.nan, p * 2]:
        with pytest.raises(ValueError):
            budget._difference(p, wrong)
