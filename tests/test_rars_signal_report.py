"""A800 validation of the training-only paired report.

    python -m pytest -q tests/test_rars_signal_report.py
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from report_rars_signal_trials import _aggregate, _improvement


# ---- Check gain units and the distinction between the two relative-error denominators
def test_rars_signal_orients_metrics() -> None:
    scores = pd.DataFrame(dict(metric=["accuracy", "auc", "logloss", "rmse"],
                               reference=[77., .83, .42, 2.], candidate=[78., .86, .39, 1.5],
                               reference_r2=[np.nan]*3+[.72], candidate_r2=[np.nan]*3+[.78]))
    result = _improvement(scores)
    np.testing.assert_allclose(result.gain, [1., .03, .03, 25.])
    assert result.symmetric.iloc[3] == pytest.approx(200.*.5/3.5)
    assert result.delta_r2.iloc[3] == pytest.approx(.06)
    assert "gain" not in scores
    with pytest.raises(ValueError, match="Invalid RMSE"):
        _improvement(scores.assign(candidate=0.))
    with pytest.raises(ValueError, match="Non-finite"):
        _improvement(scores.assign(candidate=np.inf))


# ---- One vote per table and one resample index shared by every method
def _panel() -> pd.DataFrame:
    observations = []
    for arm, multiplier in (("base", 1.), ("twice", 2.)):
        for idx, gain in enumerate([-.125, 0., .5, 2.]):
            observations.append(dict(family="classification", study="test", protocol="internal", suite="talent",
                                     dataset=str(idx), n=[1500, 2000, 16384, 20000][idx], c=idx+8,
                                     metric="accuracy", contrast="write", arm=arm, reference=85.,
                                     candidate=85.+multiplier*gain))
    return _improvement(pd.DataFrame(observations))


def test_rars_signal_bootstrap_intervals() -> None:
    report = _aggregate(_panel()).set_index(["band", "arm"])
    row = report.loc[("talent", "base")]
    assert (row.tables, row.wins, row.ties, row.losses) == (4, 2, 1, 1)
    assert row.remove_best == pytest.approx(.375/3.)
    assert row.remove_worst == pytest.approx(2.5/3.)
    other = report.loc[("talent", "twice")]
    assert other.lo == pytest.approx(2.*row.lo)
    assert other.hi == pytest.approx(2.*row.hi)
    assert report.loc[("long", "base")].tables == 2
    assert report.loc[("coded", "base")].tables == 1
    assert report.loc[("small", "base")].tables == 1
    assert np.isnan(report.loc[("small", "base")].remove_best)


def test_rars_signal_incomplete_pairs_fail() -> None:
    with pytest.raises(ValueError, match="Unbalanced panel"):
        _aggregate(_panel().iloc[1:])
    with pytest.raises(ValueError):
        _aggregate(pd.concat([_panel(), _panel()], ignore_index=True))
