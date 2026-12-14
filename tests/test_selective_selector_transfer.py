"""A800: python -m pytest tests/test_selective_selector_transfer.py."""

import json
from pathlib import Path
import sys

import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from study_selective_selector_transfer import _choose, _validate, POLICIES, MODES
from tabicl._model._anchor_policy import AnchorPlan


@pytest.mark.parametrize("k", [72, 192, 256])
def test_class_match_and_identity(k: int) -> None:
    torch.manual_seed(k)
    x = torch.randn(384, 4)
    y = (torch.arange(len(x)) ** 2 % 101) % 2
    y[:9], y[9:24] = 2, 3
    ids = {}
    for tag in POLICIES:
        rows, probes = _choose(x, y, 4, k, 135, 40, tag)
        assert len(rows) == k == rows.unique().numel() and not len(probes)
        ids[tag] = rows
    fixed = AnchorPlan.build(x, y, 4, k, 135, 40, "sample", 2048)
    assert torch.equal(fixed.ids, ids["sample"])
    for tag in ("sample", "impact", "nofloor", "value"):
        assert not torch.isin(ids[tag], fixed.probes).any()
    for a, b in (("sample", "impact"), ("nofloor", "value"), ("pure", "allvalue")):
        assert torch.equal(torch.bincount(y[ids[a]]), torch.bincount(y[ids[b]]))
    assert not torch.equal(ids["sample"], ids["impact"])


def test_independent_signatures_and_grid_validation() -> None:
    rows = [dict(strategy="dense", k=1600)]
    cfg = dict(sample_seeds=[17], profiles=["1/4"])
    for rule in POLICIES:
        for name in MODES:
            info = json.dumps(dict(id_overlap=1. if rule == "sample" else .5, class_counts="[200, 200]"))
            rows.append(dict(strategy=rule + "_" + name, profile="1/4", trial=17, active_sha=rule, row_key="x",
                             suite="longdev", dataset="d", split="0", k=400, diagnostics=info))
    data = pd.DataFrame(rows)
    assert len(_validate(data, cfg)) == len(POLICIES)
    with pytest.raises(ValueError):
        _validate(data.iloc[:-1], cfg)
    data.loc[1, "active_sha"] = "other"
    with pytest.raises(ValueError):
        _validate(data, cfg)
    data.loc[1, "active_sha"] = "sample"
    mask = data.strategy.str.startswith("impact_")
    data.loc[mask, "diagnostics"] = json.dumps(dict(id_overlap=.5, class_counts="[100, 300]"))
    with pytest.raises(ValueError):
        _validate(data, cfg)
