"""A800: python -m pytest tests/test_selective_crossed_memory.py."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from report_selective_crossed_memory import _pairs, _summary
from study_selective_crossed_memory import RULES, _angle, _grid, _parts


def test_parts_and_output_chessboard() -> None:
    a, b = _parts(1201, torch.device("cpu"), 11)
    assert len(a) == len(b) == 600 and len(torch.cat([a, b]).unique()) == 1200
    a1, b1 = _parts(1201, torch.device("cpu"), 11)
    assert torch.equal(a, a1) and torch.equal(b, b1)
    deep = {name: torch.randn(123, 5) for name in "abof"}
    scores = {name: torch.randn(123, 5) for name in "abf"}
    values = dict(_grid(deep, scores))
    assert set(values) == set(RULES)
    torch.testing.assert_close(values["aa"] + values["bb"], values["ab"] + values["ba"])
    assert np.isclose(_angle(scores["a"], scores["a"] + 23.), 1., atol=1.e-5)
    with pytest.raises(ValueError):
        _parts(399, torch.device("cpu"), 3)


def test_balanced_directions() -> None:
    rows = []
    assert not any(m.startswith(("full", "shallow")) for m in RULES)
    for method in RULES:
        info = json.dumps(dict(omitted=1025, half=512, response=.3, shared_score=.8))
        rows.append(dict(
            suite="talent", dataset="A", family="a", strict_source=True, profile="1/4", row_key="x",
            n=20000, trial=17, split="0", active_sha="q", strategy="sample_" + method,
            auc=.9 if method in ("ab", "ba") else .85, logloss=.45, brier=.3, diagnostics=info,
        ))
    df = pd.DataFrame(rows)
    summary, _ = _summary(_pairs(df))
    item = summary[summary.effect.eq("cross_minus_same")].iloc[0]
    assert np.isclose(item.d_auc, 5.) and item.d_logloss == 0.
    df.loc[0, "active_sha"] = "j"
    with pytest.raises(ValueError):
        _pairs(df)
