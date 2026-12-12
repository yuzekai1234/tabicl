"""A800: python -m pytest tests/test_selective_projection_noise.py."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_projection_noise import RULES, STRENGTH, _Noise, _writes
from tabicl._model._anchor_posterior import RowMessage


@pytest.mark.parametrize("n,d,c", [(15, 23, 2), (67, 8, 4), (6, 7, 3)])
def test_noise_equals_explicit_smoother(n, d, c):
    g = torch.Generator().manual_seed(167)
    h = torch.randn(n, d, generator=g)
    z = torch.randn(n, c, generator=g)
    z -= z.mean(1, keepdim=True)
    fit = _Noise.fit(h, z)
    x = h.double() - h.double().mean(0)
    gram = x.T @ x
    a = torch.linalg.solve(gram + torch.eye(d).double() * gram.diagonal().mean(), x.T)
    residual = torch.eye(n).double() - 1. / n - x @ a
    r = residual @ z.double()
    df = residual.square().sum()
    mass = a.square().sum()
    covariance = r.T @ r * (mass / df.clamp_min(1.))
    torch.testing.assert_close(fit.residual_df, df.float())
    torch.testing.assert_close(fit.direction_mass, mass.float())
    torch.testing.assert_close(fit.covariance, covariance.float(), atol=1e-5, rtol=1e-4)
    for tag in STRENGTH:
        assert torch.isfinite(fit.chart(tag).write).all()


def test_zero_directions():
    g = torch.Generator().manual_seed(31)
    for h, z in [(torch.ones(11, 5), torch.randn(11, 3, generator=g)),
                 (torch.randn(11, 5, generator=g), torch.ones(11, 3))]:
        fit = _Noise.fit(h, z)
        for key in RULES[4:]:
            written = fit.chart(key).message(h, z)
            assert torch.isfinite(written).all() and torch.count_nonzero(written) == 0


def test_calibration_isolation():
    g = torch.Generator().manual_seed(13)
    rows = torch.randn(1, 119, 17, generator=g)
    scores = torch.randn(119, 3, generator=g)
    order = torch.randperm(101, generator=g)
    msg = RowMessage(scores, len(order), .5, fold_order=order)
    before = dict(_writes(rows, msg, {}))
    assert list(before) == list(RULES)
    torch.testing.assert_close(before["paired"], msg(rows))
    rows[0, -1].add_(50.)
    scores[-1] *= -17.
    test = dict(_writes(rows, msg, {}))
    left, right = order.tensor_split(2)
    scores[right] += 6 * torch.randn(len(right), 3, generator=g)
    altered = dict(_writes(rows, msg, {}))
    for rule, output in before.items():
        if output is not None:
            torch.testing.assert_close(output[:, :-1], test[rule][:, :-1])
            torch.testing.assert_close(output[:, left], altered[rule][:, left])
