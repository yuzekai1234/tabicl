"""Disjoint omitted calibration and row-space interventions."""

from pathlib import Path

import pytest
import torch

def test_prior_calibration_exclusion(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _selective_posterior import OmittedPrior

    torch.manual_seed(741)
    x = torch.randn(809, 9)
    y = torch.randint(0, 3, (809,)).float()
    prior = OmittedPrior.fit(x, y, 3, 55, "none", limit=100, steps=2)
    both = torch.cat((prior.fit_ids, prior.validation_ids))
    assert torch.equal(both.sort().values, torch.arange(len(y)))
    assert len(prior.index.book.x) == len(x) - 100
    alternate = y.clone()
    alternate[prior.validation_ids] = (alternate[prior.validation_ids] + 1) % 3
    second = OmittedPrior.fit(x, alternate, 3, 55, "none", limit=100, steps=2)
    assert torch.equal(prior.index.tied.full, second.index.tied.full)
    assert torch.equal(prior.index.inverted.keys, second.index.inverted.keys)
    assert not torch.equal(prior.reader.weights, second.reader.weights)
    z = torch.randn(50, 9)
    torch.testing.assert_close(prior.read(z)[[14]], prior.read(z[[14]]), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("c", [2, 4])
def test_writes_do_not_pool_queries(c, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _selective_posterior import align_prior, encode_prior

    torch.manual_seed(142)
    x, scores = torch.randn(118, 12), torch.randn(118, c)
    rows = list(range(100)) + [114]
    for kind in ("score", "prob", "mixed"):
        data = encode_prior(scores, 100, 3, kind)
        assert data.shape == (1, len(x), 1 if c == 2 else c, 3)
        torch.testing.assert_close(data[:, rows], encode_prior(scores[rows], 100, 3, kind))
    delta = align_prior(x, scores, 100)
    torch.testing.assert_close(delta[rows], align_prior(x[rows], scores[rows], 100))
    torch.testing.assert_close(align_prior(x, torch.ones_like(scores), 100), torch.zeros_like(x))
    with pytest.raises(ValueError):
        align_prior(x, scores, len(x))
