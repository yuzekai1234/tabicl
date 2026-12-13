"""A800: python -m pytest tests/test_selective_delivery_shape.py."""

import json
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from check_selective_delivery_shape import POINTS, _fixture, _verify, study


def test_random_fixture_and_full_census() -> None:
    _, x, y, q, t, train, test = _fixture(400, 1000, 10, 10)
    assert x.shape == (400, 10) and q.shape == (1000, 10)
    assert len(set(y)) == len(set(t)) == 10
    assert not set(train).intersection(test)
    assert x.equals(_fixture(400, 1000, 10, 10)[1])


def test_quarter_identity_and_trace() -> None:
    rows = []
    for point in POINTS:
        k = 4 * study._parse(point)[1]
        stats = dict(support=[k] * 12, query=[33] * 12, calls=[1] * 12, summary=[0] * 12,
                     pairs=[k**2] * 12, query_pairs=[33 * k] * 12)
        rows.append(dict(point=point, trace=json.dumps(stats), peak_mib=218., slots=k, assigned="a"))
    df = pd.DataFrame(rows)
    _verify(df, 400, 33)
    df.loc[df.point.eq("fullunion"), "assigned"] = "b"
    with pytest.raises(ValueError, match="Mismatched"):
        _verify(df, 400, 33)
