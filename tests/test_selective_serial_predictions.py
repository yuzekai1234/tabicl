"""A800: python -m pytest tests/test_selective_serial_predictions.py."""

from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from study_selective_serial_predictions import MODES, PASSES, _verify


def _data() -> pd.DataFrame:
    return pd.DataFrame([
        dict(mode=mode, rep=i, dataset=f"t{j}", n=100 + j, q=20, latency_ms=200, peak=200,
             probability=str(j) * 64, tree="a" * 64, selected=str(j), before=800, free=16000,
             allocated=1, reserved=60 + i, private=2 * i, active_private=0)
        for mode in MODES for i in range(PASSES) for j in range(8)
    ])


def test_complete_sequence() -> None:
    row = _verify(_data())
    assert (row.post_warm == 32).all() and (row.private_growth == 8).all()


@pytest.mark.parametrize("key", ["probability", "tree", "selected", "mode"])
def test_reject_changed_work(key: str) -> None:
    z = _data()
    z.loc[20, key] = "b" * 64
    with pytest.raises(ValueError):
        _verify(z)


def test_changed_order() -> None:
    with pytest.raises(ValueError):
        _verify(_data().sort_values("dataset"))
