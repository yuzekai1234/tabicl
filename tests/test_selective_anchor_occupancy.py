"""Sufficient statistics of the omitted rows."""

import pytest
import torch

from tabicl._model._anchor_occupancy import MomentMemory, OccupancyMap


@pytest.mark.parametrize("d,pairs", [(1, 8), (4, 0), (7, 130)])
def test_centered_moment_solution(d, pairs):
    torch.manual_seed(14)
    x, y = torch.randn(200, d), torch.randint(3, (200,))
    x[:, 0] = x[:, 0].round()
    fit = MomentMemory.fit(x, y, 3, 124, bins=9, pairs=pairs)
    z = torch.cat([phi for _, phi in fit.basis.tiles(x)]).double()
    z = z - z.mean(0)
    gram = z.T @ z
    target = torch.nn.functional.one_hot(y, 3).double()
    expected = torch.linalg.solve(gram + (.1 * gram.diag().clamp_min(1.) + 16).diag(), z.T @ target)
    torch.testing.assert_close(fit.weights[..., -1].double(), expected, atol=1e-5, rtol=1e-4)
    values = fit.retrieve(x)
    torch.testing.assert_close(values[:2], fit.retrieve(x[:2]), atol=1e-5, rtol=1e-5)
    assert values.shape == (len(x), 3, 3)
    assert torch.isfinite(values).all()
    if d == 1 or not pairs:
        torch.testing.assert_close(values[..., -1], values[..., 1])


def test_interactions_and_scrambled_keys():
    x = torch.tensor([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]]).repeat(128, 1)
    y = (x.prod(1) > 0).long()
    fitted = MomentMemory.fit(x, y, 2, 41, 4, 128)
    control = MomentMemory.fit(x, y, 2, 41, 4, 128, True)
    data = fitted.retrieve(x)
    torch.testing.assert_close(fitted.basis.bounds, control.basis.bounds)
    assert data[..., 1].abs().max() < 1e-6
    assert (data[..., 2].argmax(1) == y).all()
    assert control.retrieve(x)[..., -1].abs().max() < .4
    with pytest.raises(ValueError):
        OccupancyMap.fit(x, 16, 0, 0)
