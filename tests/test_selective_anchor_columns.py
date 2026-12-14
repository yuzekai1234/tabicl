"""Omitted-bank retrieval never consumes K labels or other query statistics."""

import pytest
import torch

from tabicl._model._anchor_columns import OmittedBank, append_evidence


@pytest.mark.parametrize("mode", ["hash", "exact"])
def test_omitted_only_query_independence(mode):
    torch.manual_seed(120)
    x, y = torch.randn(213, 8), torch.randint(0, 3, (213,))
    query = torch.randn(90, 8)
    bank = OmittedBank.fit(x, y, 3, 100, 4)
    full = bank.neighbors(query, mode)
    assert full.shape == (90, 32)
    assert (full.sort(1).values.diff(dim=1) > 0).all()
    part = bank.neighbors(query[:70], mode)
    torch.testing.assert_close(part, full[:70])
    all_features = bank.features(query, full)
    limited = bank.features(query[:70], part)
    torch.testing.assert_close(limited, {key: value[:70] for key, value in all_features.items()})
    assert not torch.equal(limited["vote"], bank.features(query[:70], part, True)["vote"])
    keys = ("vote", "axis32")
    data = append_evidence(query, 39, tuple(all_features[key] for key in keys))
    torch.testing.assert_close(data[:70], append_evidence(query[:70], 39, tuple(limited[key] for key in keys)))
    torch.testing.assert_close(data[:, :8], query)
    assert data.shape == (90, 14)


def test_omitted_small_tables_and_binary_redundancy():
    bank = OmittedBank.fit(torch.zeros(11, 3), torch.arange(11) % 2, 2, 7, 0)
    query = torch.zeros(25, 3)
    near = bank.neighbors(query, "hash")
    assert (near.sort(1).values == torch.arange(11)).all()
    data = bank.features(query, near)
    extra = append_evidence(query, 9, (data["axis2"], data["vote"]))
    assert extra.shape == (25, 5) and torch.isfinite(extra).all()
    with pytest.raises(ValueError):
        append_evidence(query, 0, (data["vote"],))
