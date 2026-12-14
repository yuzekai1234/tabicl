"""Tests for the three disjoint training blocks and their receiver identities."""

from unittest.mock import patch

import numpy as np
import pytest
import torch

from _rars_reg_data import Task
import study_rars_block_reads as study


@pytest.mark.parametrize("n", [6, 7, 8, 71])
def test_partition(n: int) -> None:
    rng = torch.Generator().manual_seed(44)
    order = torch.randperm(n, generator=rng)
    folds = order.tensor_split(3)
    pairs = study._partition(folds, n)
    assert torch.equal(torch.cat([piece for _, piece in pairs]), order)
    for j, (keep, hold) in enumerate(pairs):
        assert not torch.isin(hold, keep).any()
        assert torch.equal(keep, torch.cat([x for t, x in enumerate(folds) if t != j]))


@pytest.mark.parametrize("bad", [[0, 1, 1, 3, 4, 5], [0, 1, 2], [0, 1, 2, 3, 4, 5.5]])
def test_bad_partition(bad: list) -> None:
    with pytest.raises(ValueError):
        study._partition(torch.tensor(bad).tensor_split(3), len(bad))


def test_scope() -> None:
    with pytest.raises(ValueError):
        study._path("full", 0)
    with pytest.raises(ValueError):
        study._path(Task("check", "fixture", "val", 10), 17)


def test_identity() -> None:
    ids = torch.tensor([3, 5])
    info = dict(trial=17, key="X", ids=ids, code="abc", costs=[{}]*3, subsets=["a", "b", "c"], sizes=[2]*3,
                values=[torch.zeros(3, 4, 5)])
    with patch.object(study, "_code", return_value="abc"):
        study._validate(info, 4, 8, 2, 17, "X", ids)
        with pytest.raises(ValueError):
            study._validate(info, 4, 8, 2, 17, "X", ids.flip(0))
        with pytest.raises(ValueError):
            study._validate(info, 4, 8, 2, 17, "Y", ids)
        info["values"][0][0, 0, 0] = np.nan
        with pytest.raises(ValueError):
            study._validate(info, 4, 8, 2, 17, "X", ids)
