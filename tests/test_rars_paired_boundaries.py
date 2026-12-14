"""A800 unit checks for paired replays under pre-existing duplicate masks."""

import numpy as np
import pandas as pd
import pytest

from audit_rars_paired_boundaries import KEYS, _summary, _verify


def _rows() -> pd.DataFrame:
    rows = []
    for i, kept in enumerate((0, 40, 80)):
        row = dict(protocol="classification", suite="tabarena", name=str(i), scope="all", subset="strict",
                   c=2, q=100, kept=kept, valid=int(kept > 0), splits=1, auc_valid=int(kept > 40),
                   auc_q=kept if kept > 40 else 0, coverage=kept/100.)
        for arm in [*KEYS.values(), "full"]:
            row[arm+"_acc"] = .7 if kept else np.nan
            row[arm+"_auc"] = .8 if kept > 40 else np.nan
            row[arm+"_logloss"] = .51 if kept else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def test_agreement_with_sealed_original() -> None:
    new = _rows()
    old = new[[x for x in new.columns if not x.startswith(("baseline", "both"))]].copy()
    new.loc[2, "proposed_acc"] = .99
    assert _verify(new, old) == 27
    old.loc[2, "late_acc"] = .77
    with pytest.raises(AssertionError):
        _verify(new, old)


def test_report_declares_empty_masks_and_single_class() -> None:
    data = _summary(_rows())
    a = data[(~data.half) & (data.control == "late") & (data.method == "proposed")]
    assert len(a) == 3 and len(KEYS) == 15
    assert list(a.tables) == [2, 1, 0]
    assert list(a.queries) == [120, 80, 0]
    assert list(a.excluded) == [1, 2, 0]
    assert set(data[data.half & (data.metric == "acc")].tables) == {1}
