"""A800: python -m pytest tests/test_selective_draws.py."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from report_selective_draws import COMPARE, SEEDS, _rates, _summarize


def _fixture() -> pd.DataFrame:
    rows = []
    for name, suite, family, values in [
        ("u", "a", "A", [[-.55, 0., .4, .5, .2], [-.7] * 5]),
        ("v", "a", "A", [[-.2] * 5]),
        ("w", "b", "B", [[.1] * 5]),
    ]:
        for split, scores in enumerate(values):
            for seed, value in zip(SEEDS, scores):
                for ref in COMPARE:
                    rows.append(dict(n=32768, dataset=name, family=family, strict_source=True, suite=suite,
                                     split=str(split), sample_seed=seed, reference=ref, profile="1/4",
                                     point="dual", d_auc=value, d_logloss=-value))
    return pd.DataFrame(rows)


def test_mean_vs_one_draw_risk() -> None:
    frame = _rates(_fixture())
    row = frame[(frame.dataset == "u") & (frame.split == "0")].iloc[0]
    assert row.d_auc > 0 and row.hidden_02 and not row.all_02
    assert np.isclose(row.loss_05, .2) and np.isclose(row.excess_02, .07)
    assert np.isclose(row.joint_harm, .2) and np.isclose(row.joint_win, .6)
    assert frame[frame.dataset == "v"].loss_02.eq(0.).all()


def test_fold_average_before_source_average() -> None:
    tables, summary = _summarize(_rates(_fixture()))
    assert np.isclose(tables[tables.dataset == "u"].loss_02, .6).all()
    row = summary[summary.scope == "strict_source"].iloc[0]
    assert row.units == 2 and np.isclose(row.loss_02, .15)
    assert np.isclose(row.all_05, .125) and np.isclose(row.all_win, .5)


@pytest.mark.parametrize("error", ["duplicate", "missing", "seed", "nan"])
def test_no_selective_removal_of_seeds(error: str) -> None:
    rows = _fixture()
    if error == "duplicate":
        rows = pd.concat([rows, rows.iloc[:1]])
    if error == "missing":
        rows = rows.iloc[1:]
    if error == "seed":
        rows.loc[0, "sample_seed"] = 99
    if error == "nan":
        rows.loc[0, "d_auc"] = np.nan
    with pytest.raises(ValueError):
        _rates(rows)
