"""A800. python -m pytest tests/test_rars_saturation.py"""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_rei_recipe import calibrate
from _rars_saturation import BASES, SCOPES, _energy, bounded, proposals


# ---- Changing an internal query must not alter the calibration or any other query
@pytest.mark.parametrize("scope", SCOPES)
@pytest.mark.parametrize("basis", BASES)
def test_rars_radius_isolation(scope: str, basis: str) -> None:
    gen = torch.Generator().manual_seed(192)
    x = torch.randn(18, 4, 7, generator=gen)
    y = torch.randn(9, 4, 7, generator=gen)
    u, v, d = bounded(x, y, [3, 2, 2], scope, basis)
    y[-1] *= 1.e5
    m, n, e = bounded(x, y, [3, 2, 2], scope, basis)
    assert d == e and sum(d) == u.size(-1)
    assert torch.equal(u, m) and torch.equal(v[:-1], n[:-1])
    assert torch.isfinite(n).all()
    if basis == "bounded" and scope == "global":
        assert _energy(n)[-1] <= 2.001*_energy(x).mean()


def test_rars_radius_typed() -> None:
    x = torch.ones(4, 3, 2)
    with pytest.raises(ValueError):
        bounded(x, x, [3], "global", "pair")
    for scope in SCOPES:
        u, v, _ = bounded(x, x, [1, 1], scope, "deviation")
        assert torch.isfinite(u).all() and torch.equal(u, v)


def test_rars_radius_control_and_receiver() -> None:
    gen = torch.Generator().manual_seed(813)
    torch.set_num_threads(1)
    order = torch.randperm(20, generator=gen)
    y, u = torch.arange(20)%3, torch.arange(35)%3
    data = [[torch.randn(n, 3, d, generator=gen) for d in (2, 3, 4, 1, 2)] for n in (33, 35, 13)]
    ref = calibrate(y, u, order, data)
    original = dict(proposals(y, u, order, data))
    assert torch.equal(original["check"].logits, ref.logits)
    assert torch.equal(original["check"].parts, ref.parts)
    changed = y.clone()
    changed[order[:10]] = (changed[order[:10]]+1)%3
    other = dict(proposals(changed, u, order, data))
    assert len(original) == 1+len(SCOPES)*len(BASES)
    for name, read in original.items():
        assert torch.equal(read.parts[order[:10]], other[name].parts[order[:10]])
        assert torch.equal(read.logits[order[:10]], other[name].logits[order[:10]])
        assert read.parts.shape == (33, 3, 5)
