"""Numerical and split-identity checks for the classification review on A800.

    python -m pytest -q tests/test_rars_audit.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("catboost")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="RARS audit runs on A800")

from _rars_compact_score import _votes, metric
from audit_rars_boundaries import signatures


@pytest.mark.parametrize("c", [2, 8, 46, 100])
def test_ordered_inverse_distance_votes(c):
    gen = torch.Generator(device="cuda").manual_seed(481)
    ids = torch.randint(c, (73, 64), device="cuda", generator=gen)
    weights = torch.rand(len(ids), 64, generator=gen, device="cuda").pow(2)
    wanted = torch.zeros(len(ids), c, dtype=torch.float64).scatter_add_(1, ids.cpu(), weights.cpu().double())
    actual = _votes(ids, weights, c, ordered=True)
    assert torch.equal(actual, _votes(ids, weights, c, ordered=True))
    assert torch.allclose(actual.double().cpu(), wanted, atol=1.e-7, rtol=3.e-7)
    assert torch.allclose(_votes(ids, weights, c, ordered=False), actual, atol=1.e-6, rtol=2.e-6)


def test_only_weighted_votes_can_change():
    gen = torch.Generator(device="cuda").manual_seed(481)
    inputs = torch.randn(382, 9, generator=gen, device="cuda")
    labels = torch.arange(330, device="cuda") % 17
    args = inputs[:330], labels, inputs[330:], 17, 17
    raw = metric(*args, ordered=False)
    first = metric(*args, ordered=True)
    second = metric(*args, ordered=True)
    assert torch.equal(first["N"], raw["N"])
    assert torch.equal(first["V"], second["V"])
    assert torch.equal(first["V"][:, :, [0, 1, 2, 3, 6]], raw["V"][:, :, [0, 1, 2, 3, 6]])
    assert torch.allclose(first["V"], raw["V"], atol=4.e-6, rtol=1.e-6)


def test_feature_equivalence_definitions():
    x = pd.DataFrame({"a": [0., -0., 5., 5., np.nan], "b": [5., 5., 0., 0., 0.],
                      "s": pd.Categorical(["c", "c", "c", None, "c"])})
    exact, strong = signatures(x, False)
    coarse, loose = signatures(x, True)
    assert strong[0] == strong[1] and strong[0] != strong[2]
    assert loose[0] == loose[1] == loose[2] and loose[3] != loose[2] and loose[4] != loose[3]
    y = x[["s", "a", "b"]]
    assert signatures(y, False)[0] != exact
    assert signatures(y, True) == (coarse, loose)


def test_missing_values_and_numeric_precision():
    s = pd.DataFrame({"x": [1., 1.+1.e-9, np.nan, -np.nan]})
    _, exact = signatures(s, False)
    _, loose = signatures(s, True)
    assert exact[0] != exact[1] and exact[2] == exact[3]
    assert loose[0] == loose[1] and loose[2] == loose[3]
    t = pd.DataFrame({"q": ["None", None, "null", ""]})
    assert len(set(signatures(t, False)[1])) == 4
