"""A800: python -m pytest tests/test_selective_boost_write.py."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("xgboost")

import study_selective_boost_write as study


# ---- Check both training row IDs and the precise prediction order
def test_shallow_score_isolation(monkeypatch):
    x = torch.arange(22).float().view(11, 2)
    y = torch.arange(8) % 3
    k = torch.tensor([7, 4, 2])
    fits = []

    def fit(train, labels, query, c, seed):
        fits.append((train, labels, query))
        return {256: torch.full((len(query), c), len(train))}

    monkeypatch.setattr(study.external, "_boost", fit)
    monkeypatch.setattr(study, "_clock", lambda: 5.)
    full, omitted, info = study._forests(x, y, k, 3, 11)
    assert full.shape == (3, 3) and (full == 8).all()
    assert omitted.shape == (6, 3) and (omitted == 5).all()
    assert info["k"] == 3 and info["n"] == 8
    expected = torch.tensor([0, 1, 3, 5, 6])
    assert torch.equal(fits[0][0], x[:8]) and torch.equal(fits[0][2], x[8:])
    assert torch.equal(fits[1][0], x[expected]) and torch.equal(fits[1][1], y[expected])
    assert torch.equal(fits[1][2], torch.cat((x[k], x[8:])))
    for bad in (torch.tensor([8, 3]), torch.tensor([3, 3]), torch.tensor([-1, 2])):
        with pytest.raises(ValueError):
            study._forests(x, y, bad, 3, 11)
