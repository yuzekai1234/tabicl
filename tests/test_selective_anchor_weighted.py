"""Exact multiplicity routing with independent query rows."""

import pytest
import torch

from tabicl._model import _anchor_weighted
from tabicl._model._anchor_cache import AnchorKV
from tabicl._model._anchor_weighted import LabeledRuns, weighted_view
from tabicl._model._tiled_context import tiled_logits
from tabicl._model.inference_config import InferenceConfig
from tabicl._model.tabicl import TabICL


def test_equal_features_unequal_labels_and_hash_collisions(monkeypatch):
    x = torch.tensor([[0., 2.], [1., 1.], [-0., 2.], [0., 2.], [1., 1.]])
    y = torch.tensor([1., 0., 0., 1., 0.])
    runs = LabeledRuns.build(x, y)
    assert torch.equal(runs.ids, torch.tensor([0, 1, 2]))
    assert torch.equal(runs.counts, torch.tensor([2, 2, 1]))
    monkeypatch.setattr(_anchor_weighted, "_fingerprint", lambda x, _: torch.zeros(len(x), dtype=torch.long))
    runs = LabeledRuns.build(x, y)
    torch.testing.assert_close(x[runs.ids][runs.inverse], x)
    torch.testing.assert_close(y[runs.ids][runs.inverse], y)
    assert torch.equal(runs.counts, runs.inverse.bincount())


@pytest.mark.parametrize("scaling", [False, "ssmax", "qassmax-mlp-elementwise"])
@pytest.mark.parametrize("grouping", ["same", False])
def test_inducing_and_deep_attention_match_expanded_source(scaling, grouping):
    torch.manual_seed(617)
    model = TabICL(
        max_classes=3, embed_dim=16, col_num_blocks=2, col_nhead=2, col_num_inds=8, row_num_blocks=2,
        row_nhead=2, row_num_cls=2, icl_num_blocks=3, icl_nhead=2, col_feature_group=grouping,
        zero_init=False, col_ssmax=scaling, icl_ssmax=scaling,
    ).eval()
    config = InferenceConfig()
    config.update_from_dict({name: dict(device=torch.device("cpu"), use_amp=False, use_fa3=False, offload=False)
                             for name in ("COL_CONFIG", "ROW_CONFIG", "ICL_CONFIG")})
    ids = torch.repeat_interleave(torch.arange(19), torch.randint(1, 8, (19,)))
    ids = ids[torch.randperm(len(ids))]
    x = torch.randn(19, 7)[ids]
    y = torch.randint(3, (19,)).float()[ids]
    q = torch.randn(18, 7)
    runs = LabeledRuns.build(x, y)
    op = weighted_view(model, runs.counts, len(x))
    def forward(m, data, labels):
        return tiled_logits(m, torch.cat((data, q))[None], labels[None], config, 3, "fp32", cell_limit=181)
    ref = forward(model, x, y)
    sub, labels = x[runs.ids], y[runs.ids]
    torch.testing.assert_close(forward(op, sub, labels), ref, atol=2e-5, rtol=2e-5)
    assert (forward(model, sub, labels) - ref).abs().max() > 1e-5
    cached, _ = AnchorKV.prefill(op, sub, labels, config, 3, "fp32")
    torch.testing.assert_close(cached.logits(op, q, config), ref[0], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(forward(model, x, y), ref, atol=0, rtol=0)
    assert {p.data_ptr() for p in model.parameters()} == {p.data_ptr() for p in op.parameters()}
    with pytest.raises(ValueError):
        weighted_view(model, torch.tensor([0., 2.]), 2)
