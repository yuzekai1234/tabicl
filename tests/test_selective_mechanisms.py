"""A800: python -m pytest tests/test_selective_mechanisms.py."""

from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import report_selective_mechanisms as report


def test_unique_cohort():
    ids = [{key: "same" for key in [*report.KEYS, *report.scale.SHAPE]} for _ in range(3)]
    part = pd.DataFrame(ids).assign(sample_seed=report.SEEDS, auc=[.6, .8, .9])
    assert report._align(part, part.iloc[::-1]).auc.tolist() == [.6, .8, .9]
    for wrong in (part.assign(active_sha="swapped"), part.assign(row_key="other"), part.iloc[[0, 0, 2]], part[:2]):
        with pytest.raises(ValueError):
            report._align(part, wrong)


@pytest.mark.parametrize("local", [True, False])
def test_grid(local):
    keys = {(role + "." + arm) for role, arms in report.REQUIRED.items()
            for arm in arms if role != "local" or local} | {"native.dense"}
    grid = report._grid(local)
    assert "native.fullblend" in grid["native.dual"] and "boost.fullblend" in grid["native.dual"]
    for tag, refs in grid.items():
        assert tag in keys and set(refs) <= keys
        assert tag not in refs and len(refs) == len(set(refs))
