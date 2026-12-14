"""A800: python -m pytest tests/test_selective_nested.py."""

from pathlib import Path
import sys

import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_fixed_teacher import _subset
from _selective_nested import POINTS, _budget, _expand, _stamp
from measure_selective_nested import COMPARISONS, _audit, _summarize


@pytest.mark.parametrize("n,q", [(19, 2), (8, 1), (65, 38)])
def test_overlay(n, q):
    ids = torch.randperm(n)[:(n + 3) // 4]
    k = len(ids)
    x = torch.randn(1, n + q, 9)
    delta = torch.randn(1, k + q, 9)
    full = _expand(delta, n, ids)
    keep = _subset(x, n, ids)
    torch.testing.assert_close(_subset(x + full, n, ids), keep + delta)
    assert not full[0, :n][~torch.isin(torch.arange(n), ids)].any()
    assert _stamp(keep, delta, ids) == _stamp(keep, _subset(full, n, ids), ids)
    assert _stamp(keep, delta, ids) != _stamp(keep.flip(1), delta, ids)
    with pytest.raises(ValueError):
        _expand(delta, n, torch.zeros_like(ids))


def _records():
    base = dict(suite="longdev", dataset="example", family="test", strict_source=False, row_key="abc",
                split="0", auc=.92, logloss=.4, fit_ms=100., predict_ms=110., peak_mib=100., n=18000, q=1600)
    rows = []
    for rep in (-1, 0, 1, 2):
        for point in POINTS:
            work = _budget(point, base["n"], base["q"])
            trace = "a" * 64 if point in ("carry", "overlay") and rep == -1 else ""
            rows.append(dict(**base, rep=rep, point=point, **work, active_sha="d" * 64, input_sha=trace,
                             cold_ms=999. if rep == -1 else 200. + rep + 10 * work["banks"],
                             unshifted_auc=.9, unshifted_logloss=.42))
    return pd.DataFrame(rows)


def test_only_selected_get_the_update():
    table, summary = _summarize(_audit(_records()))
    assert len(table) == len(COMPARISONS)
    assert summary.loc[summary.point == "dual", "cold_ms"].iloc[0] == 211
    assert summary.loc[summary.point == "fullwrite", "cold_ms"].iloc[0] == 251
    raw = summary[summary.point == "unshifted"].iloc[0]
    assert pd.isna(raw.speed) and raw.d_auc == pytest.approx(-2.0)
    assert raw.d_logloss == pytest.approx(.02)


@pytest.mark.parametrize("key", ["active_sha", "input_sha", "support_updates", "auc", "geometry"])
def test_no_unmatched_fits(key):
    data = _records()
    index = data.index[(data.point == "carry") & (data.rep == -1)][0]
    data.loc[index, key] = "b" * 64 if key.endswith("sha") else 0
    with pytest.raises(ValueError):
        _audit(data)
