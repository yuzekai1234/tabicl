"""A800: python -m pytest tests/test_selective_residual_geometry.py.

These checks concern the fitted linear surrogate only. No implication is
made for the ranking, decoded probabilities or the pretrained classifier.
"""

import pytest
import torch

from tabicl._model._anchor_posterior import Pullback, RowMessage


@pytest.mark.parametrize("n,d,c", [(503, 24, 2), (127, 48, 7), (19, 32, 10), (8, 3, 10), (2, 48, 3)])
@pytest.mark.parametrize("rank_deficient", [False, True])
def test_inverse_is_penalized_least_squares(n, d, c, rank_deficient):
    generator = torch.Generator().manual_seed(27)
    h = torch.randn(n + 12, d, generator=generator)
    z = torch.randn(n + 12, c, generator=generator)
    if rank_deficient:
        z[:, 1:] = z[:, :1] * torch.arange(1, c)
    z -= z.mean(1, keepdim=True)
    decoder = Pullback.fit(h[:n], z[:n])
    x, y = (h - decoder.center).double(), (z - decoder.offset).double()
    read = decoder.read.double()
    error = y - x @ read
    rho = .1 * read.square().sum(0).mean().clamp_min(1e-6)
    # Reference solution in hidden coordinates, not the class-dimensional solve.
    ridge = read @ read.T + rho * torch.eye(d, dtype=torch.double)
    best = torch.linalg.solve(ridge, read @ error.T).T
    change = decoder.message(h, z).double()
    torch.testing.assert_close(change, best, atol=2e-5, rtol=4e-5)
    for gain in (.25, .5, 1., 2.):
        moved = y - (x + gain * change) @ read
        assert torch.all(moved.norm(dim=1) <= error.norm(dim=1) + 1e-5)
        assert torch.all(change.norm(dim=1) <= error.norm(dim=1) / (2 * rho.sqrt()) + 1e-5)
    # Rank is an exact-arithmetic claim. With two fit rows, FP32 centering and
    # the regularized inversion can yield a nonzero second singular value.
    # Check rank on a separate FP64 construction, then test the FP32 result
    # against that independent target in norm instead of thresholding rank.
    hx = h.double() - h[:n].double().mean(0)
    zy = z.double() - z.double().mean(1, keepdim=True)
    zy -= zy[:n].mean(0)
    xtx = hx[:n].T @ hx[:n]
    reference = torch.linalg.solve(
        xtx + xtx.diagonal().mean().clamp_min(1e-5) * torch.eye(d, dtype=hx.dtype), hx[:n].T @ zy[:n]
    )
    penalty = .1 * reference.square().sum(0).mean().clamp_min(1e-6)
    matrix = reference @ reference.T + penalty * torch.eye(d, dtype=hx.dtype)
    target = torch.linalg.solve(matrix, reference @ (zy - hx @ reference).T).T
    assert torch.linalg.matrix_rank(target, atol=1e-9, rtol=1e-9) <= min(d, c - 1, n - 1)
    assert (change - target).norm() <= 5e-5 * target.norm().clamp_min(1.)


@pytest.mark.parametrize("mode", ["constant", "unrelated", "rankone"])
def test_null_directions_and_no_readout_claim(mode):
    # A centered score matrix orthogonal to the hidden columns also gives no message.
    h = torch.tensor([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
    s = torch.tensor([[1.], [1.], [-1.], [-1.]])
    if mode == "rankone":
        s = h[:, :1]
    if mode == "constant":
        h = torch.full_like(h, 3.5)
    z = torch.cat((s, -s), 1)
    chart = Pullback.fit(h, z)
    move = chart.message(h, z)
    if mode == "rankone":
        assert move[:, 0].norm() > 0
        torch.testing.assert_close(move[:, 1], torch.zeros(4))
        # The same improvement in proxy error can increase an unrelated head's error.
        before = (-h[:, 0] - s[:, 0]).square().sum()
        after = (-(h + .5 * move)[:, 0] - s[:, 0]).square().sum()
        assert after > before
    else:
        torch.testing.assert_close(move, torch.zeros_like(h))


def test_cross_fitted_groups_have_their_own_guarantee():
    gen = torch.Generator().manual_seed(58)
    k, q = 83, 11
    h = torch.randn(1, k + q, 32, generator=gen)
    z = torch.randn(k + q, 5, generator=gen)
    z -= z.mean(1, keepdim=True)
    order = torch.randperm(k, generator=gen)
    update = RowMessage(z, k, .5, fold_order=order)(h)
    calls = [(rows, rows) for rows in order.tensor_split(2)]
    calls.append((slice(0, k), slice(k, None)))
    for fit, recv in calls:
        mapper = Pullback.fit(h[0, fit], z[fit])
        x = h[0, recv] - mapper.center
        e = z[recv] - mapper.offset - x @ mapper.read
        new = e - update[0, recv] @ mapper.read
        assert torch.all(new.norm(dim=1) <= e.norm(dim=1) + 1e-5)
