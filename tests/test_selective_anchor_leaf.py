"""Leaf replay must reproduce the original updates on the same observations."""

import pytest
import torch

from tabicl._model._anchor_boost import ResidualTables
from tabicl._model._anchor_leaf import _leaf_indices, replay, signals


@pytest.mark.parametrize("classes", [2, 4])
def test_replay_identity_and_shared_geometry(classes):
    torch.manual_seed(49)
    x = torch.randn(1454, 11)
    y = torch.randint(classes, (1400,))
    x[:, 5] = x[:, 5].round()
    model = ResidualTables.fit(x[:1400], y, classes, 24, stages=(2, 5, 9), sample=801,
                               rate=.25, depth=6, candidates=7, ridge=2.)
    replayed = replay(model, x[:1400], y, 2., .25)
    assert model.columns is replayed.columns and model.thresholds is replayed.thresholds
    torch.testing.assert_close(model.tables, replayed.tables)
    torch.testing.assert_close(model.retrieve(x[1400:]), replayed.retrieve(x[1400:]))
    all_addresses = torch.stack(list(_leaf_indices(model, x, cells=4 * len(x))))
    short = torch.stack(list(_leaf_indices(replayed, x[1400:], cells=1)))
    torch.testing.assert_close(all_addresses[:, 1400:], short)
    first = replay(model, x[:443], y[:443], 2., .25)
    assert first.cuts is model.cuts
    assert not torch.allclose(first.tables, model.tables)
    result = signals("contrast", model.retrieve(x[1400:]) - first.retrieve(x[1400:]))
    assert list(result) == ["contrast0", "contrast1", "contrast2"]
    assert result["contrast1"].shape == (54, classes)
    with pytest.raises(ValueError):
        replay(model, x, y, 2., .25)
