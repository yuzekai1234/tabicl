"""A800: python -m pytest tests/test_selective_bipartite.py."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_bipartite import VARIANTS, Walk, _write
from tabicl._model._anchor_posterior import RowMessage


def _data() -> tuple:
    rng = torch.Generator().manual_seed(379)
    return torch.randn(97, 16, generator=rng), torch.randn(97, 5, generator=rng)


@pytest.mark.parametrize("method", ["walk", "diffuse", "root"])
def test_explicit_row_transition(method: str) -> None:
    x, z = _data()
    chart = Walk.fit(x, z, method)
    h = (x - x.mean(0)).double()
    p = z.double().softmax(1)
    t = (p / p.sum(0)) @ p.T
    torch.testing.assert_close(t.sum(0), t.new_ones(len(x)))
    assert torch.linalg.eigvalsh(t).min() >= -1.e-12
    if method == "root":
        v, u = torch.linalg.eigh(t)
        t = (u * v.clamp_min(0.).sqrt()) @ u.T
    target = t @ h
    if method != "diffuse":
        c = h.T @ h
        c.diagonal().add_(c.diagonal().mean())
        target = target - h @ torch.linalg.solve(c, h.T @ target)
    torch.testing.assert_close(chart.apply(x, z), target.float(), atol=2.e-6, rtol=2.e-5)


@pytest.mark.parametrize("method", VARIANTS)
def test_energy_bound_and_small_signal(method: str) -> None:
    x, z = _data()
    for amplitude in (10., 1., .1, .001, 0.):
        s = z * amplitude
        delta = Walk.fit(x, s, method).apply(x, s)
        p = s.double().softmax(1)
        chi = (p - p.mean(0)) / p.mean(0).sqrt()
        eta = torch.linalg.matrix_norm(chi, 2) / len(x) ** .5
        exp = 2 if method in ("walk", "diffuse") else 1
        assert eta <= 1 + 1.e-9
        assert delta.norm() <= (x - x.mean(0)).norm() * eta ** exp + 1.e-5
        if amplitude == 0.:
            assert delta.count_nonzero() == 0


@pytest.mark.parametrize("method", VARIANTS)
def test_permutations_and_fold_isolation(method: str) -> None:
    x, z = _data()
    active = 75
    order = torch.arange(active)
    msg = RowMessage(z, active, .5, fold_order=order)
    result = _write(x[None], msg, method)
    reverse = RowMessage(z.flip(1), active, .5, fold_order=order)
    torch.testing.assert_close(result, _write(x[None], reverse, method), atol=2.e-5, rtol=2.e-4)
    changes = z.clone()
    first, second = order.tensor_split(2)
    changes[second] *= -5
    changed = _write(x[None], RowMessage(changes, active, .5, fold_order=order), method)
    torch.testing.assert_close(changed[:, first], result[:, first])
    assert not torch.allclose(changed[:, second], result[:, second])
    short = RowMessage(z[:active + 1], active, .5, fold_order=order)
    torch.testing.assert_close(result[:, :active + 1], _write(x[None, :active + 1], short, method))


def test_zero_information_and_shapes() -> None:
    x, z = _data()
    for name in VARIANTS:
        for u, v in [(x, z[:1].expand_as(z)), (x[:1].expand_as(x), z), (x, z * 1.e5)]:
            value = Walk.fit(u, v, name).apply(u, v)
            assert torch.isfinite(value).all()
        assert Walk.fit(x, z * 0., name).apply(x, z).count_nonzero() == 0
        assert Walk.fit(x * 0., z, name).apply(x, z).count_nonzero() == 0
    with pytest.raises(ValueError):
        Walk.fit(x, z, "new")
    with pytest.raises(ValueError):
        Walk.fit(x, z, "root").apply(x, z[:, :3])
