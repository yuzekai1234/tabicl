"""A800: python -m pytest tests/test_selective_signal.py."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_signal import VARIANTS, _chart, _strength, _write
from tabicl._model._anchor_posterior import Pullback, RowMessage


def _fixture() -> tuple[torch.Tensor, RowMessage]:
    rng = torch.Generator().manual_seed(217)
    x = torch.randn(1, 495, 9, generator=rng)
    z = torch.randn(495, 3, generator=rng)
    z -= z.mean(1, keepdim=True)
    order = torch.randperm(431, generator=rng)
    return x, RowMessage(z, 431, .5, fold_order=order)


def test_variance_endpoints_and_offset_invariance() -> None:
    assert _strength(torch.zeros(64, 3)) == 0.
    assert _strength(torch.eye(4) * 200.) == 1.
    _, msg = _fixture()
    value = _strength(msg.scores)
    assert 0 < value < 1.
    torch.testing.assert_close(_strength(msg.scores + torch.arange(495.)[:, None]), value)
    with pytest.raises(ValueError):
        _strength(torch.ones(32, 1))


def test_relative_shrinkage_cancels_logit_scale() -> None:
    h, msg = _fixture()
    x, z = h[0], msg.scores
    v = Pullback.fit(x, z).message(x, z)
    scaled = Pullback.fit(x, z * .1).message(x, z * .1)
    torch.testing.assert_close(v, scaled, rtol=1.e-4, atol=1.e-4)
    for rule in VARIANTS:
        ref = _chart(x, z, x, z, rule)[0]
        weak = _chart(x, .1 * z, x, .1 * z, rule)[0]
        assert weak.norm() < .2 * ref.norm()


def test_absolute_bound() -> None:
    h, msg = _fixture()
    k, z = msg.active, msg.scores
    x, q = h[0, :k], h[0, k:]
    w = Pullback.fit(x, z[:k])
    residual = z[k:] - w.offset - (q - w.center) @ w.read
    energy = (x - w.center).square().sum(1).mean()
    d = _chart(x, z[:k], q, z[k:], "absolute")[0]
    # Unit gain, before multiplying by 1/2.
    assert torch.all(4. * d.square().sum(1) * (z.size(1) - 1) <= residual.square().sum(1) * energy + 1.e-6)


@pytest.mark.parametrize("rule", VARIANTS)
def test_folds_and_other_queries_are_isolated(rule: str) -> None:
    h, msg = _fixture()
    base, info = _write(h, msg, rule)
    a, b = msg.fold_order.tensor_split(2)
    msg.scores[-1] *= 100.
    h[:, -1] *= 100.
    next_value, other = _write(h, msg, rule)
    assert info == other
    torch.testing.assert_close(base[:, :-1], next_value[:, :-1])
    msg.scores[b] *= 100.
    h[:, b] *= 100.
    changed = _write(h, msg, rule)[0]
    torch.testing.assert_close(changed[:, a], base[:, a])


@pytest.mark.parametrize("rule", VARIANTS)
def test_vanishing_contrast(rule: str) -> None:
    h, msg = _fixture()
    msg.scores.zero_()
    out = _write(h, msg, rule)[0]
    assert out.count_nonzero() == 0
