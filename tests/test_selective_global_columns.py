"""Test the endpoints of the column cut and independent routing of K and Q."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tabicl._model._tiled_context import tiled_rows
from tabicl._model.tabicl import TabICL


@pytest.mark.parametrize("features", [4, 11])
def test_column_prefix_endpoints(monkeypatch, features):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _selective_global_columns import carry_rows

    torch.manual_seed(42)
    model = TabICL(max_classes=3, embed_dim=16, col_num_blocks=3, col_nhead=2, col_num_inds=8,
                   row_num_blocks=2, row_nhead=2, row_num_cls=2, icl_num_blocks=2, icl_nhead=2, zero_init=False).eval()
    cfg = SimpleNamespace(ROW_CONFIG=SimpleNamespace(use_amp=False))
    x = torch.randn(55, features)
    y = torch.randint(3, (39,)).float()
    ids = torch.randperm(39)[:11]
    keep = torch.cat((ids, torch.arange(39, 55)))
    full = tiled_rows(model, x[None], y[None], cfg, "fp32")[:, keep]
    local = tiled_rows(model, x[keep][None], y[ids][None], cfg, "fp32")
    for depth, expected in ((0, local), (3, full)):
        value = carry_rows(model, x, y, ids, cfg, depth, precision="fp32", cells=128)
        torch.testing.assert_close(value, expected, rtol=5.e-5, atol=1.e-5)

    size = model.col_embedder.feature_grouping(x[None]).size(-1)
    extra = torch.randn(1, len(keep), 2, size)
    for depth, disjoint in [(1, False), (2, True), (3, True)]:
        def run(t):
            return carry_rows(model, t, y, ids, cfg, depth, extra, disjoint, "fp32", cells=128)

        original = run(x)
        x2 = x.clone()
        x2[48:] += 100
        torch.testing.assert_close(run(x2)[:, :-7], original[:, :-7], atol=1.e-5, rtol=5.e-5)
        x2 = x.clone()
        x2[torch.arange(39)[~torch.isin(torch.arange(39), ids)]] += 2
        assert not torch.allclose(run(x2), original)
