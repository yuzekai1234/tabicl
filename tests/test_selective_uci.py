"""A800: python -m pytest tests/test_selective_uci.py."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_uci import DIGESTS, TASKS, Task, _events, _frame, _signature, _split


def test_registered_archives() -> None:
    assert len(TASKS) == 7 and {v.code for v in TASKS.values()} == set(DIGESTS)
    assert all(len(s) == 64 for s in DIGESTS.values())


def test_event_counts_without_order_as_input() -> None:
    x, y = _events(b" 2  1\n  1  2\n -1.0 0\n 3.25  4\n")
    assert x.shape == (3, 2) and y.tolist() == ["signal", "signal", "background"]
    with pytest.raises(ValueError):
        _events(b"3  1\n 1 2\n")


def test_native_split_and_target_cleaning() -> None:
    a = _frame(b"3, woman, a\n2, ?, b\n", skipinitialspace=True, na_values=["?"])
    b = _frame(b"| header\n5, other, b.\n", skipinitialspace=True, comment="|")
    _, train, y, test, w, t, v = _split(Task(2, 3, 2, 2, 2), [a, b])
    assert train.isna().sum().sum() == 1 and len(test) == 1
    assert y.tolist() == ["a", "b"] and w.tolist() == ["b"]
    assert _signature(t, v) != _signature(v, t)
    assert _signature(t, v) != _signature(t[::-1], v)
    with pytest.raises(ValueError):
        _split(Task(2, 3, 2, 2, 1), [a, b])


def test_first_column_is_label_when_requested() -> None:
    x, y = _frame(b"1,2,3\n-1,4,5\n", target=0)
    assert x.to_numpy().tolist() == [[2, 3], [4, 5]]
    assert y.tolist() == ["1", "-1"]


def test_stratified_is_complete_and_stable() -> None:
    block = _frame(b"1,2,a\n3,4,b\n" * 50)
    spec = Task(44, 100, 2, 2)
    *_, a, b = _split(spec, [block])
    *_, c, d = _split(spec, [block])
    assert not set(a) & set(b) and len(a) == 80 and len(b) == 20
    assert np.array_equal(a, c) and np.array_equal(b, d)
    assert np.unique(block[1][b], return_counts=True)[1].tolist() == [10, 10]
