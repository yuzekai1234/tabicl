"""Check the per-head law exchange independently of the frozen model. A800 only."""

from __future__ import annotations

from math import sqrt

import pytest
import torch

from _rars_group_transport import diagnostic, law, partial, partitions, route, samples, target_gain


# ---- Algebra and endpoint checks on grouped and ungrouped SDPA
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dim", [32, 64])
def test_conditional_reconstruction(device: str, dim: int) -> None:
    torch.manual_seed(551)
    y = torch.tensor([0, 3, 1, 3, 1, 1, 0, 1, 1, 3, 2], device=device)
    groups, levels = partitions(y, True, 2)
    assert levels.tolist() == [0, 1, 2, 3]
    assert list(map(len, groups["t"])) == list(map(len, groups["r"]))
    for part in groups.values():
        q = torch.randn(2, 1, 19, 3, dim, device=device).transpose(2, 3)
        k = torch.randn(2, 1, len(y), 3, dim, device=device).transpose(2, 3)
        v = torch.randn_like(k[0])
        logits = q.double() @ k.double().transpose(-2, -1)/sqrt(dim)
        a = logits.softmax(-1)
        for r in range(2):
            weight = law((q[r], k[r]), part)
            gp = torch.stack([a[r, ..., j].sum(-1) for j in part], -1)
            torch.testing.assert_close(weight.double(), gp, rtol=2.e-5, atol=1.e-6)
            for s in range(2):
                value = route((q[s], k[s]), v, weight, part)
                check = torch.zeros_like(a[s])
                for i, idx in enumerate(part):
                    check[..., idx] = a[s, ..., idx]*gp[..., i:i+1]/a[s, ..., idx].sum(-1, keepdim=True)
                torch.testing.assert_close(value.double(), check @ v.double(), rtol=2.e-5, atol=1.e-6)
                if s == r:
                    torch.testing.assert_close(value.double(), a[r] @ v.double(), rtol=2.e-5, atol=1.e-6)
            o, z = partial(q[r], k[r], v)
            torch.testing.assert_close(z.double(), logits[r].logsumexp(-1), rtol=2.e-5, atol=1.e-6)
            assert o.shape == q[r].shape


def test_group_logsumexp_under_extreme_contrast() -> None:
    q = torch.tensor([[[[100., 100.]]]])
    k = torch.tensor([[[[-30., -30.], [30., 30.], [30., 30.]]]])
    part = partitions(torch.tensor([5, 6, 6]), True, 50)[0]["t"]
    p0 = law((q, k), part)
    p1 = law((-q, k), part)
    torch.testing.assert_close(route((-q, k), k, p0, part), k[:, :, 1:2])
    torch.testing.assert_close(route((q, k), k, p1, part), k[:, :, :1])


def test_conditional_direction_and_diagnostics() -> None:
    y = torch.tensor([0, 1, 0])
    g = torch.tensor([[1., 0.], [0., 1.], [1., 0.]], dtype=torch.float64)
    m = {"t": g, "r": g.flip(0)}
    idx = samples(2, y.device)
    k = torch.tensor([[[[0.], [1.], [0.]]]])
    q = torch.tensor([[[[1.], [1.]]]])
    pairs = [(-q, k), (q, k)]
    diag, dist = diagnostic(pairs, m, idx, y, True)
    assert diag[0] > 0. and diag[1] > 0.
    torch.testing.assert_close(diag[:2], diag[2:4])
    pos = target_gain(dist, torch.tensor([1, 1]), torch.arange(2), True)
    assert pos.item() > 0.
    assert target_gain(dist, torch.tensor([2, 2]), torch.arange(2), True) == 0.
    _, loc = diagnostic(pairs, m, idx, y.float(), False)
    gain = target_gain(loc, torch.tensor([1, 1]), torch.arange(2), False)
    expected = ((1.-dist[0, :, 1])**2-(1.-dist[1, :, 1])**2).mean()
    torch.testing.assert_close(gain, expected)


def test_panel_groups_and_invalid_inputs() -> None:
    y = torch.tensor([2.] * 1000)
    g, _ = partitions(y, False, 7)
    assert len(g["t"]) == 8
    assert all(len(p) == 125 for p in g["r"])
    assert torch.equal(torch.cat(g["t"]), torch.arange(len(y)))
    assert torch.equal(torch.cat(g["r"]).sort().values, torch.arange(len(y)))
    assert samples(len(y), y.device).unique().numel() == 64
    with pytest.raises(ValueError):
        partitions(torch.tensor([1., 1.2]), True, 7)
    with pytest.raises(ValueError):
        samples(0, y.device)
