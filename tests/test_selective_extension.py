"""A800: python -m pytest tests/test_selective_extension.py."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_extension import Task, _floor, _unique_split, _split, _xy


def test_no_label_or_group_selected_by_a_duplicate() -> None:
    x = pd.DataFrame(dict(a=np.arange(128) % 16, b=["cat", None] * 64))
    a, b = _unique_split(x)
    assert not set(x.a.iloc[a]).intersection(set(x.a.iloc[b]))
    tr, te = _unique_split(x.set_axis(np.arange(128) + 500))
    np.testing.assert_array_equal(a, tr)
    np.testing.assert_array_equal(b, te)


def test_remove_id_and_weight_and_clean_labels() -> None:
    raw = pd.DataFrame({0: [99, 98], 1: [2, 4], 2: [1.3, 5.], 3: [" a.", " b."]})
    x, y = _xy(raw, 3, (0, 2))
    assert x.shape == (2, 1) and list(x.iloc[:, 0]) == [2, 4] and list(y) == ["a", "b"]
    with pytest.raises(ValueError):
        _xy(pd.DataFrame({"y": ["a", None]}), "y")


def test_floor_features_only() -> None:
    raw = pd.DataFrame({f"WAP{j:03d}": [101, -30] for j in range(1, 521)})
    raw = raw.assign(FLOOR=[4, 0], PHONEID=[1, 1], LONGITUDE=[0, 0])
    x, y = _floor(raw)
    assert x.shape == (2, 520) and (x.iloc[0] == 101).all() and list(y) == ["4", "0"]
    with pytest.raises(ValueError):
        _floor(raw.drop(columns=["WAP017"]))


@pytest.mark.parametrize("code", [117, 227, 310])
def test_boundaries_are_immutable(code: int) -> None:
    task = Task(code, 8, 1, 2, 6)
    x, y = pd.DataFrame({"x": range(8)}), np.arange(8) % 2
    parts = [(x, y)] if code == 227 else [(x.iloc[:6], y[:6]), (x.iloc[6:], y[6:])]
    split, a, b, q, r, tr, te = _split(task, parts)
    assert list(tr) == list(range(6)) and list(te) == [6, 7] and len(b) == 6
    assert split == ("human-prior-to-later" if code == 227 else "files")
    y[6:] = 0
    with pytest.raises(ValueError):
        _split(task, parts)
