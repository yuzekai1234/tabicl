"""Paired-contrast checks for the matched-fold development comparison."""

from __future__ import annotations

import pandas as pd
import pytest
import torch

from _rars_matched_folds import BASE, CLASS_ONLY
from report_rars_matched_folds import KEYS, _changes, _checks, _comparisons


@pytest.mark.parametrize("real", [False, True])
def test_measurements(real: bool) -> None:
    rows = []
    names = BASE if real else BASE+CLASS_ONLY
    readouts = ("write_w0", "write_w1") if real else ("write",)
    for j, base in enumerate([2., 4., 6.]):
        for mode in (*readouts, "unfused_vs_locked"):
            for i, arm in enumerate(names):
                row = dict(family="regression" if real else "classification", study="test", protocol="check",
                           suite="dev", dataset="id", n=34, c=0, repeat=j+1, trial=j+17, arm=arm, contrast=mode,
                           metric="rmse" if real else "accuracy", candidate=base+.5*i, reference=7.)
                if real:
                    row.update(candidate_r2=.71-.02*i, reference_r2=.35)
                rows.append(row)
    raw = pd.DataFrame(rows).sample(frac=1., random_state=17)
    paired = _comparisons(raw, real)
    trials = _changes(paired)
    tables = _changes(paired.drop(columns=["trial", "repeat"]).groupby(KEYS, as_index=False).mean(numeric_only=True))
    assert len(trials) == len(tables)*3
    focus = tables[tables.contrast.eq("fixed0" if real else "fixed60")].set_index("arm")
    assert focus.loc["matched", "gain"] == pytest.approx(-12.5 if real else .5)
    assert focus.loc["vs_swapped", "gain"] == pytest.approx(12.5 if real else -.5)
    if real:
        assert focus.loc["matched_write", "gain"] == pytest.approx(62.5)
        assert focus.loc["vs_swapped", "delta_r2"] == pytest.approx(.02)
    with pytest.raises(ValueError):
        _comparisons(raw.iloc[:-1], real)
    raw.loc[1, "reference"] += .2
    with pytest.raises(ValueError):
        _comparisons(raw, real)


def test_changed_support() -> None:
    stats = torch.tensor([[1., 2., .3, 1.1, .4, 4., .5, .3, 0., 1.e-10]], dtype=torch.float64)
    meta = dict(k=4, n=15, suite="dev", dataset="id", trial=17, q=3)
    assert _checks(meta, stats, "classification", 1)[0]["active"] == 1
    for index, value in ((2, .5), (8, 1.e-13), (9, 1.e-4)):
        other = stats.clone()
        other[0, index] = value
        with pytest.raises(ValueError):
            _checks(meta, other, "classification", 1)
