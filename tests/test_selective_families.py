"""A restricted posterior must match its standalone fit and ignore unrelated queries."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tabicl._model._anchor_posterior import OmittedPrior


@pytest.mark.parametrize("classes", [2, 4])
def test_restricted_single_book(classes, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from study_selective_families import SETS, _families

    gen = torch.Generator().manual_seed(42)
    x = torch.randn(900, 7, generator=gen)
    x[450:480] = x[0]
    y = torch.randint(classes, (900,), generator=gen)
    source = SimpleNamespace(x=x[:725], y=y[:725], classes=classes)
    labels = y[725:871]
    target = x[725:]
    signals = dict(_families(source, labels, target, 17, "low"))
    assert set(signals) == set(SETS)
    for tag, budget in (("all", "low"), ("notree", "none")):
        direct = OmittedPrior.fit(
            source.x, source.y, classes, 17, budget, anchors=(target[:len(labels)], labels), leave_one_out=True,
        )
        torch.testing.assert_close(direct.read(target, len(labels)), signals[tag])
    short = dict(_families(source, labels, target[:-5], 17, "low"))
    for key in SETS:
        torch.testing.assert_close(short[key], signals[key][:-5], rtol=1e-5, atol=1e-5)
