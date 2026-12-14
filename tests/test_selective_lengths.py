"""A800: python -m pytest tests/test_selective_lengths.py."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from report_selective_lengths import _band, _summarize


def test_intervals():
    values = pd.Series([4097, 8192, 8193, 16383, 16384, 32767, 32768, 65535, 65536, 900000])
    assert list(_band(values)) == [4097, 4097, 8193, 8193, 16384, 16384, 32768, 32768, 65536, 65536]
    with pytest.raises(ValueError):
        _band(pd.Series([4096]))


def test_family_equal_weight_and_trimming():
    data = pd.DataFrame([
        dict(
            suite="tabarena" if i == 0 else "talent", dataset=str(i), n=20000 + i, d=3, q=100,
            lower=16384, profile="1/4", baseline="optimized", family=str(min(i, 1)), strict_source=True,
            cold_ms=1., ref_cold_ms=2., log_speed_cold_ms=np.log(2.), d_auc=1. if i else -1.,
            d_logloss=.02 * i, tail_logloss=np.nan,
        ) for i in range(4)
    ])
    summary = _summarize(data)
    rows = summary[summary.scope == "strict_source"].set_index("lower")
    assert rows.loc["all_long", "units"] == 2
    assert rows.loc["all_long", "d_auc"] == 0.
    assert rows.loc["all_long", "joint"] == 1
    assert rows.loc["except_largest_two", "d_logloss"] == pytest.approx(.01)
    assert rows.loc["all_long", "speed_cold_ms"] == pytest.approx(2.)
