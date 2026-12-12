"""Support-fitted distance controls."""

import pytest
import torch

from tabicl._model._anchor_calibration import RetrievalCalibration, neighborhood_terms
from tabicl._model._anchor_metric import MAPS, MetricReader, SupportMap


@pytest.mark.parametrize("mode", MAPS)
def test_query_independence_and_probe_exclusion(mode):
    torch.manual_seed(18)
    x = torch.randn(160, 8)
    x[:, :3] = torch.randint(4, (160, 3)).float()
    x[:, 3] = 0.
    y = torch.randint(3, (160,))
    v, probes = torch.arange(120), torch.arange(120, 160)
    fit = MetricReader.fit(x, y, 3, v, 13, mode, 4)
    alt = y.clone()
    alt[probes] = (alt[probes] + 2) % 3
    other = MetricReader.fit(x, alt, 3, v, 13, mode, 4)
    torch.testing.assert_close(fit.metric.precision, other.metric.precision)
    assert torch.isfinite(fit.metric.bank).all()
    assert fit.lookup(x[probes], True).max() < 120
    assert fit.lookup(x[probes], False).max() >= 120
    z = fit.mapping.apply(x)
    assert z.size(1) == (17 if mode in ("indicator", "mixed") else 16 if mode == "hybrid" else 8)
    torch.testing.assert_close(z[:7], fit.mapping.apply(x[:7]))


def test_linear_identical_to_original():
    torch.manual_seed(47)
    x, y = torch.randn(220, 11), torch.randint(2, (220,))
    p = torch.randperm(220)[:25]
    ids = torch.arange(220)[~torch.isin(torch.arange(220), p)][:64]
    index = RetrievalCalibration.fit(x, y, 2, ids, p, 20, 16, False)
    reader = MetricReader.fit(x, y, 2, index.visible, 20, "linear", 16)
    scores = torch.randn(len(p), 2)
    for probe in [True, False]:
        near = reader.lookup(x[p], probe)
        terms = neighborhood_terms(scores, y, ids, near)
        ref = index.terms(x[p], scores, calibration=probe)
        for key in terms:
            torch.testing.assert_close(terms[key], ref[key])


def test_full_indicator_cap_and_unknown_values():
    x = torch.arange(13).float()[:, None].expand(-1, 60)
    f = SupportMap.fit(x, "indicator")
    assert len(f.features) == 13 * 39
    q = f.apply(torch.full((1, 60), 100.))
    assert q.shape == (1, 21 + 13 * 39)
    assert q[0, 21:].sum() == 0
    result = SupportMap.fit(x, "mixed").apply(x)
    assert torch.isfinite(result).all()
    with pytest.raises(ValueError):
        SupportMap.fit(x, "unknown")
