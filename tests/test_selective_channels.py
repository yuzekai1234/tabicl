"""Structural checks for the per-channel representation study."""

from pathlib import Path

import torch

from tabicl._model._anchor_calibration import Calibration, _center
from tabicl._model._anchor_groups import RankGroups


def test_channel_extraction_and_query_invariance(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from study_selective_channels import ARMS, _channels, _evidence
    from tabicl._model._anchor_posterior import OmittedPrior

    gen = torch.Generator().manual_seed(744)
    x = torch.randn(665, 6, generator=gen)
    y = torch.randint(3, (600,), generator=gen)
    ids = torch.arange(141)
    k = len(ids)
    source = RankGroups.fit(x[:600], y, 3, ids, ids[:0], 91, pairs=False)
    target = torch.cat((x[ids], x[600:]))
    prior = OmittedPrior.fit(source.x, source.y, 3, 91, "low", anchors=(x[ids], y[ids]), leave_one_out=True)
    reader, terms = _evidence(source, y[ids], target, 91, "low")
    keep = torch.cat((ids, torch.tensor([159, 173, 158])))
    outputs = dict(_channels(reader, terms, k))
    partial = dict(_channels(reader, {key: value[keep] for key, value in terms.items()}, k))
    assert tuple(outputs) == ARMS
    torch.testing.assert_close(outputs["flat"], prior.read(target, k))
    for name, values in outputs.items():
        assert torch.isfinite(values).all()
        torch.testing.assert_close(values[keep], partial[name], rtol=2e-4, atol=2e-5)


def test_constant_channels_have_no_variation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from study_selective_channels import _channels

    names = ("deep", "pool1", "pair32", "exact1", "tree0")
    model = Calibration(names, torch.ones(len(names)))
    terms = {key: _center(torch.ones(100, 3)) for key in names}
    for _, features in _channels(model, terms, 75):
        assert not features.any()
