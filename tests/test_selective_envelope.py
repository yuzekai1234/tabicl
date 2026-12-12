"""A800: python -m pytest tests/test_selective_envelope.py."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from study_selective_envelope import ARMS, DEN, FIXED, OBSERVE, _audit, _gaps, _grid, _mix, _summary
from eval_clf import metrics


def _sample() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = torch.Generator().manual_seed(5)
    logits = {s: torch.randn(15, 3, generator=rng) for s in OBSERVE}
    for arm, tag in FIXED.items():
        logits[tag] = .75 * logits[ARMS[arm]] + .25 * logits["shallow"]
    classes, y, order = np.arange(3), np.arange(15) % 3, np.array([2, 0, 1])
    grid = _grid(logits, order, classes, y, classes)
    keys = dict(suite="test", dataset="toy", split="0", row_key="rows")
    records = []
    for tag in OBSERVE:
        pred = logits[tag].softmax(1).numpy()[:, order]
        records.append(dict(**keys, trial=17, profile="1/4", n=65536, k=16384, q=15, family="toy",
                            strict_source=True, active_sha="ids", **metrics(y, classes, pred, classes),
                            strategy=tag if tag == "dense" else "sample_" + tag))
    return pd.DataFrame(records), pd.DataFrame(grid).assign(**keys)


def test_no_output_tuning() -> None:
    raw, curves = _sample()
    checks = _audit(raw, raw, curves)
    assert len(checks) == len(OBSERVE) and checks.auc.max() == 0
    tables, summary = _summary(raw, curves)
    assert len(tables) == len(summary) == (2 * (DEN + 1) + 3) * len(ARMS)
    assert set(summary.units) == {1}
    for _, rows in _gaps(raw, curves).groupby("arm"):
        lower = rows[rows.reference == "bound_all"].iloc[0]
        assert lower.d_auc == rows.d_auc.min()
        assert lower.d_logloss == rows.d_logloss.max()


def test_probability_and_logit_are_distinct() -> None:
    x, z = torch.tensor([[10., 0.]]), torch.tensor([[-2., 2.]])
    a, b = _mix(x, z, "logits", 8), _mix(x, z, "proba", 8)
    assert a[0, 0] > .9 and b[0, 0] < .6
    with pytest.raises(ValueError):
        _mix(x, z, "proba", -1)


@pytest.mark.parametrize("error", ["ids", "missing", "duplicate", "score", "other"])
def test_screen_incomplete_grid(error: str) -> None:
    raw, curves = _sample()
    original = raw.copy()
    if error == "ids":
        original.loc[0, "active_sha"] = "unknown"
    if error == "missing":
        curves = curves.iloc[:-1]
    if error == "duplicate":
        curves.loc[0] = curves.iloc[1]
    if error == "score":
        curves.loc[0, "auc"] = .01
    if error == "other":
        curves.loc[0, "mode"] = "other"
    with pytest.raises(ValueError):
        _audit(raw, original, curves)


def test_bound_is_per_split_not_chosen_after_averaging() -> None:
    raw, curves = _sample()
    raw = pd.concat([raw, raw.assign(split="1")], ignore_index=True)
    other = curves.assign(split="1", auc=1. - curves.auc, logloss=2. - curves.logloss)
    curves = pd.concat([curves, other], ignore_index=True)
    t, _ = _summary(raw, curves)
    fixed = t[t.reference.str.startswith(("logits", "proba"))]
    assert np.allclose(fixed.d_auc, fixed.iloc[0].d_auc)
    assert t[t.reference == "bound_all"].d_auc.max() < fixed.d_auc.min()
