"""Paired regression calibration safety tests for pytest on A800."""

import numpy as np
import pytest
import torch

from _rars_reg_reader import Evidence, _weights
from study_rars_reg_refit import MODES, calibrated


@pytest.mark.parametrize("arm", MODES)
def test_refit_population_only_changes_queries(arm: str) -> None:
    rng = torch.Generator().manual_seed(19)

    def normal(*shape: int) -> torch.Tensor:
        return torch.randn(shape, dtype=torch.float64, generator=rng)

    k, q = 21, 8
    y, u = normal(k), normal(62)
    b, c = normal(len(u), 22), normal(len(u), 22)
    basis, refit = normal(k+q, 22), normal(q, 22)
    order = torch.randperm(k, generator=rng)
    x, z = order.tensor_split(2)
    weights = torch.stack([_weights(basis[i], y[i]) for i in (z, x, slice(k))])
    values = normal(k+q)
    for dest, w in zip((x, z, slice(k, None)), weights, strict=True):
        values[dest] = basis[dest] @ w
    forecast = refit @ weights[-1]
    spread = ((refit-forecast[:, None]).square() @ weights[-1]).sqrt()
    risk = float((values[:k]-y).square().mean().sqrt())
    notes = Evidence(values, order, forecast.numpy(), spread.numpy(), risk, dict(enumerate(weights[-1].tolist())), {})
    new, coeff, _ = calibrated(notes, basis, refit, b, c, y, u, weights, arm)
    assert torch.equal(coeff[:2], weights[:2]) and torch.equal(new.scores[:k], values[:k])
    assert risk == new.risk
    if arm == "old" or arm.startswith("read_"):
        assert torch.equal(values, new.scores)
    # The output-side refit cannot change weights or deep inputs, even at queries.
    second, v, _ = calibrated(notes, basis, refit if arm == "old" else refit+1., b, c, y, u, weights, arm)
    assert torch.equal(v, coeff) and torch.equal(second.scores, new.scores)
    if arm != "old":
        np.testing.assert_allclose(second.refit, new.refit+1.)
