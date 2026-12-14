"""A800: python -m pytest tests/test_selective_counterfactual.py."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_counterfactual import RULES, _writes
from tabicl._model._anchor_posterior import RowMessage


# ---- Identical views, partial receiver changes and independent queries
def _outputs(h, mirror, msg):
    return {tag: (x, u) for tag, x, u in _writes(h, mirror, msg)}


def test_view_coordinate_checks():
    gen = torch.Generator().manual_seed(70)
    h = torch.randn(1, 110, 24, generator=gen)
    mirror = torch.randn(1, 91, 24, generator=gen)
    z = torch.randn(110, 4, generator=gen)
    msg = RowMessage(z, 91, .5, fold_order=torch.randperm(91, generator=gen))
    identical = _outputs(h, h[:, :91].clone(), msg)
    assert tuple(identical) == RULES
    for x, update in identical.values():
        assert torch.equal(x, h)
        if update is not None:
            torch.testing.assert_close(update, identical["paired"][1])
    variants = _outputs(h, mirror, msg)
    assert msg.projection is None
    assert torch.equal(variants["support"][1][:, 91:], variants["paired"][1][:, 91:])
    assert torch.equal(variants["query"][1][:, :91], variants["paired"][1][:, :91])
    assert not torch.equal(variants["mirrored"][1], variants["paired"][1])
    altered = h.clone()
    altered[:, -1] += 10
    for tag, (x, update) in _outputs(altered, mirror, msg).items():
        assert x.shape == h.shape and torch.equal(x[:, 91:], altered[:, 91:])
        if update is not None:
            torch.testing.assert_close(update[:, :-1], variants[tag][1][:, :-1])
    with pytest.raises(ValueError):
        list(_writes(h, mirror[:, 1:], msg))
