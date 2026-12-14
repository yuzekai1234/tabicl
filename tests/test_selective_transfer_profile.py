"""A800: python -m pytest tests/test_selective_transfer_profile.py."""

from pathlib import Path
import sys

import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from profile_selective_transfer import POINTS, QUARTER, _audit, _counts
from tabicl._model._anchor_ivf import _pack


@pytest.mark.parametrize("rows,groups,paths,width,tile", [(50, 7, 3, 47, 32), (1, 1, 1, 19, 8), (1037, 64, 16, 491, 32)])
def test_tile_counters(rows, groups, paths, width, tile):
    selected = torch.arange(paths).expand(rows, -1)
    _, slots, _ = _pack(selected, groups, tile)
    stats = _counts(rows, groups, width, paths, 17, tile)
    assert stats["tile_scores"] == slots.numel() * width
    assert stats["centroid_scores"] == rows * groups
    assert stats["returned"] == rows * 17
    assert stats["list_slots"] <= stats["tile_scores"]


def test_observed_rows_and_query_scores():
    terms = _counts(3400, 16, 256, 16, 64, 32)
    row = dict(
        suite="talent", dataset="fixture", split="0", row_key="r", n=10000, q=900, k=2500,
        active_sha="a" * 64, deep_pairs=12 * 2500 * 3400, fit=1., predict=2., cold=3., columns=.7,
        row_transformer=.3, icl=.5, **terms,
    )
    data = pd.DataFrame([dict(row, point=p, rep=i) for p in POINTS for i in range(-1, 3)])
    truth = pd.DataFrame([dict(row, strategy="sample_dual", profile="1/4", trial=17)])
    _audit(data, truth)
    with pytest.raises(ValueError):
        _audit(data, truth.assign(active_sha="b" * 64))
    data.loc[data.point == QUARTER, "lookup_rows"] = 900
    with pytest.raises(ValueError):
        _audit(data, truth)
