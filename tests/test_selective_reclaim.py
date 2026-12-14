"""A800 checks for the matched geometry and calibration ablations."""

from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize("classes", [2, 5])
def test_reclaimed_estimator(monkeypatch, classes):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _selective_crossfit import Geometry
    from _selective_fold_bank import variants as fold
    from _selective_reclaim import RULES, variants
    from tabicl._model._anchor_posterior import OmittedPrior

    g = torch.Generator().manual_seed(919)
    u = torch.randn((552, 7), generator=g)
    y = torch.randint(classes, (len(u),), generator=g)
    x = torch.randn((144, 7), generator=g)
    labels = torch.randint(classes, (99,), generator=g)
    prior = OmittedPrior.fit(u, y, classes, 23, "wide", anchors=(x[:99], labels), leave_one_out=True)
    full = Geometry.fit(u, y, classes, 23, "wide")
    shift = torch.randn(classes, generator=g)
    arms = {key: (z, e) for key, z, e in variants(prior, full, x, labels, shift)}
    assert set(arms) == set(RULES) - {"original"}
    assert all(torch.isfinite(z).all() and torch.isfinite(e).all() for z, e in arms.values())
    reference = prior.read(x, 99)
    torch.testing.assert_close(arms["vvr"][0], reference, rtol=1.e-4, atol=1.e-4)
    torch.testing.assert_close(arms["vvr"][1], reference[99:] + shift, rtol=1.e-4, atol=1.e-4)
    expected = next(z for name, z in fold(full, x, labels) if name == "masked")
    torch.testing.assert_close(arms["uuk"][0], expected, rtol=1.e-4, atol=1.e-4)
