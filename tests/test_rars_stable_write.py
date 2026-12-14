"""Check the compact formal operation against all corresponding development candidates.

    python -m pytest -q tests/test_rars_stable_write.py
"""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_operator_variance import candidates, deletion
from _rars_stable_write import ARMS, shrink, update
from _rars_unified import EvidenceField, inject


# ---- One support or zero slope are valid limiting cases
@pytest.mark.parametrize("n", [1, 2, 16, 64, 170])
def test_compact_trace(n: int) -> None:
    rng = torch.Generator().manual_seed(59)
    x, y = torch.randn(n, 64, generator=rng), torch.randn(n, 11, generator=rng)
    x -= x.mean(0)
    y -= y.mean(0)
    p, _, _, b = deletion(x, y)
    slope, g = shrink(x, y)
    assert torch.equal(p, slope)
    exact = (1.-b.diagonal().sum().clamp_min(0.)/p.square().sum().clamp_min(1.e-12)).clamp(0., 1.)
    assert torch.equal(g, exact)
    assert torch.equal(shrink(x, y*0)[0], torch.zeros_like(p))


@pytest.mark.parametrize("k", [2, 49, 161])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_development_replay(k: int, device: str) -> None:
    rng = torch.Generator(device=device).manual_seed(87)
    h = torch.randn(k+15, 64, device=device, generator=rng)
    t = torch.randn(k+15, 9, device=device, generator=rng)
    order = torch.randperm(k, device=device, generator=rng)
    field = EvidenceField(t, order, .628)
    before = h.clone()
    expected = dict(candidates(h, field, 4.))
    for mode in ARMS:
        d, g = update(h, field, 4., mode)
        assert torch.equal(d, expected[mode])
        assert g.shape == (3,) and g.min() >= 0. and g.max() <= 1.
        hh, tt = h.clone(), t.clone()
        hh[-1] *= 32
        tt[-1] += 500
        changed, altered = update(hh, EvidenceField(tt, order, .628), 4., mode)
        assert torch.equal(g, altered)
        assert torch.equal(changed[:-1], d[:-1])
    assert torch.equal(h, before)
    if k == 2:
        joint = inject(h, field)
        assert torch.equal(update(h, field, 4.)[0][:k], joint[:k])
    with pytest.raises(ValueError):
        update(h, field, -4.)
