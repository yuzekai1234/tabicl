"""The table-local CUDA graph must execute all steps and advance the score buffer."""

import pytest
import torch

from tabicl._model._anchor_boost import ResidualTables
from tabicl._model._anchor_graph import fit_graph


@pytest.mark.parametrize("n,d,classes", [(1011, 5, 2), (2204, 9, 4)])
def test_workspace_matches_eager(n, d, classes):
    torch.manual_seed(6101)
    x, y = torch.randn(n, d), torch.randint(classes, (n,))
    args = dict(classes=classes, seed=81, stages=(2, 4, 9), depth=5, candidates=7, sample=1024)
    ref = ResidualTables.fit(x, y, **args)
    for capture in (False, True):
        model = fit_graph(x, y, **args, capture=capture)
        torch.testing.assert_close(ref.tensors(), model.tensors())
    with pytest.raises(ValueError):
        fit_graph(x, y, **(args | {"stages": ()}))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a capture-capable GPU")
@pytest.mark.parametrize("n,d,classes", [(1024, 5, 2), (2101, 10, 3)])
def test_capture_predictive_trajectory(n, d, classes):
    torch.manual_seed(6101)
    x = torch.randn(n, d, device="cuda")
    x[:n // 2, 0] = -1.
    x[n // 2:, 0] = 1.
    y = (x[:, 0] > 0.).long()
    args = dict(classes=classes, seed=81, stages=(1, 3, 9), depth=4, candidates=9, sample=1259)
    first = fit_graph(x, y, **args)
    second = fit_graph(x, 1 - y, **args)
    for labels, model in ((y, first), (1 - y, second)):
        raw = fit_graph(x, labels, **args, capture=False)
        captured, expected = model.retrieve(x), raw.retrieve(x)
        # Atomic sums at a gain tie can legitimately change later splits.
        assert torch.isfinite(captured).all()
        assert (captured.softmax(1) - expected.softmax(1)).abs().mean() < .015
        assert (captured[..., -1].argmax(1) == labels).float().mean() > .99
        assert captured[..., -1].abs().mean() > captured[..., 0].abs().mean()
        assert (model.tables[-1] - model.tables[0]).abs().max() > 1e-3
