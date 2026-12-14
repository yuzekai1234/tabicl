"""Internal form of the evidence-correspondence tests. Run with PYTHONPATH=src:scripts."""

from __future__ import annotations

import pandas as pd
import pytest
import torch

from _rars_condition import ARMS, candidates
from report_rars_condition import KEYS, _check, _gains, _pairs


# ---- These are scores, not forecasts. The two rotations must be averaged in score space.
def _rows(real: bool = True) -> pd.DataFrame:
    rows = []
    adjustments = {"label_hold_plus": 1., "label_hold_minus": -2., "label_free_plus": 2., "label_free_minus": 2.}
    for i, level in enumerate((8., 9., 13.)):
        for name in ARMS:
            for route in (("write_w0", "write_w1") if real else ("write",)) + ("unfused_vs_locked",):
                x = dict(family="regression" if real else "classification", study="test", protocol="single",
                         suite="dev", dataset="table", repeat=i+1, trial=i+5, n=100, c=0, arm=name,
                         metric="rmse" if real else "logloss", contrast=route, reference=18.,
                         candidate=level+adjustments.get(name, 0.))
                if real:
                    x.update(candidate_r2=.7-.01*adjustments.get(name, 0.), reference_r2=.4)
                rows.append(x)
    return pd.DataFrame(rows)


@pytest.mark.parametrize("real", [True, False])
def test_swaps(real: bool) -> None:
    raw = _pairs(_rows(real).sample(frac=1., random_state=34), real)
    tables = _gains(raw.drop(columns=["repeat", "trial"]).groupby(KEYS, as_index=False).mean(numeric_only=True))
    locked = tables[tables.contrast == ("fixed0" if real else "fixed60")].set_index("arm")
    unit = 10. if real else 1.
    assert locked.loc["label_loss_hold", "gain"] == pytest.approx(-.5*unit)
    assert locked.loc["label_loss_free", "gain"] == pytest.approx(2.*unit)
    assert locked.loc["label_preserved", "gain"] == pytest.approx(2.5*unit)
    if real:
        assert locked.loc["label_preserved", "delta_r2"] == pytest.approx(.025)
        assert locked.loc["label_loss_free", "symmetric"] == pytest.approx(400./22.)
    assert "write" not in set(tables[tables.contrast == "unfused"].arm)
    assert _gains(raw).shape[0] == len(tables)*3


def test_swaps_fail_closed() -> None:
    raw = _rows()
    with pytest.raises(ValueError):
        _pairs(raw.iloc[:-1], True)
    with pytest.raises(ValueError):
        _pairs(pd.concat((raw, raw.iloc[:1])), True)
    raw.loc[1, "reference"] += 1.
    with pytest.raises(ValueError):
        _pairs(raw, True)


def test_rotation_receipts() -> None:
    generator = torch.Generator().manual_seed(151)
    record = []
    d = torch.randn(25, 7, generator=generator)
    b = torch.randn(21, 1, generator=generator)
    x = torch.randn(25, 1, generator=generator)
    candidates(d, torch.randperm(len(b), generator=generator), b, x, record)
    row = dict(n=81, k=21, suite="dev", dataset="table", trial=4)
    data = torch.stack(record)
    assert len(_check(row, data, "regression", 1)) == 4
    with pytest.raises(ValueError):
        _check(row, data, "regression", 2)
    data[0, 0, 0, 6] += .1
    with pytest.raises(ValueError):
        _check(row, data, "regression", 1)
