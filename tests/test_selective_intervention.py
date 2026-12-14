"""Check the direction and information boundary of the fitted latent correction."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from study_selective_intervention import _transport


def test_intervention_probes_and_queries() -> None:
    g = torch.Generator().manual_seed(123)
    h = torch.randn(100, 24, generator=g)
    s = torch.randn(100, 5, generator=g)
    cfg = 50, 1., 1., .05
    full = _transport(h, s, *cfg)
    torch.testing.assert_close(full[:50], h[:50])
    torch.testing.assert_close(full[:51], _transport(h[:51], s[:51], *cfg), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(_transport(h, s, 50, 0., 1., .05), h)
    torch.testing.assert_close(_transport(h, torch.ones_like(s), *cfg), h)


def test_intervention_recovers_visible_coordinates() -> None:
    g = torch.Generator().manual_seed(456)
    h = torch.randn(512, 32, generator=g)
    s = h[:, :4].clone()
    s[400:] += .3
    out = _transport(h, s, 400, 1., 1e-5, 1e-5)
    torch.testing.assert_close(out[:, :4], s, atol=5e-5, rtol=1e-5)
    torch.testing.assert_close(out[:, 4:], h[:, 4:], atol=5e-5, rtol=1e-5)
