"""Regression tests for the cheap metric encoder, run on A800-80G-8."""

import pytest
import torch
from torch.nn import functional as F

from tabicl._model._feature_reader import FeatureMemory, FeatureReader, _pack, _read_votes
from tabicl._model._selective import RowMemory, predict_rows, stratified_indices
from tabicl._model.inference_config import InferenceConfig
from tabicl._model.learning import ICLearning
from tabicl._model.tabicl import TabICL


def test_rbf_read_matches_brute_force():
    torch.manual_seed(318)
    z, q = torch.randn(2, 31, 5), torch.randn(2, 6, 5)
    weights, scale = torch.randn(2, 3, 6, 5).softmax(-1), torch.tensor([0.25, 4.0, 30.0])
    y = F.one_hot(torch.arange(62).view(2, -1) % 4, 4).float()
    full, small = _pack(z, y, 3), _pack(z[:, :5], y[:, :5], 3)
    a, s = _read_votes(q, weights, scale, full, small, 4)
    dist = (q[:, :, None] - z[:, None]).square()
    score = -(dist[:, None] * weights.unsqueeze(3)).sum(-1) * scale[None, :, None, None]
    torch.testing.assert_close(a, score.softmax(-1) @ y[:, None], atol=5e-6, rtol=1e-5)
    torch.testing.assert_close(s, score[..., :5].softmax(-1) @ y[:, None, :5], atol=5e-6, rtol=1e-5)


def test_feature_statistics_independent_of_class_ids_and_query_rows():
    torch.manual_seed(889)
    x, y = torch.randn(2, 73, 45), torch.arange(146).view(2, -1) % 4
    x[:, :, 6] = y
    x[:, :, :4] = 0.
    m = FeatureMemory.fit(x, y, 4, 8)
    assert (m.cols[:, 0] == 6).all() and m.valid.all()
    assert m.z.shape == (2, 73, 8)
    other = FeatureMemory.fit(x, (y + 2) % 4, 4, 8)
    torch.testing.assert_close(m.stats, other.stats, atol=5e-6, rtol=1e-5)
    torch.testing.assert_close(m.transform(x), m.z)
    torch.testing.assert_close(m.transform(x[:, :1]), m.z[:, :1])


@pytest.mark.parametrize("scope,count", [("both", 9), ("query", 3)])
@torch.no_grad()
def test_metric_uses_inactive_support_but_limits_deep_addresses(scope, count):
    """Changing an inactive label can affect output without adding any deep rows."""
    torch.manual_seed(89)
    p = ICLearning(max_classes=4, out_dim=4, d_model=16, num_blocks=2, nhead=2,
                    dim_feedforward=32, zero_init=False).eval()
    reader = FeatureReader(16, 4, (0, 1), scope=scope).eval()
    for layer in reader.output.values():
        torch.nn.init.normal_(layer.weight, std=0.05)
    hidden = torch.randn(1, 9, 16)
    raw = torch.randn(1, 23, 8)
    raw[:, -1] = raw[:, 7]
    y = torch.arange(20)[None] % 4
    ids = torch.arange(6)[None]
    sizes = []
    hook = reader.route["0"].register_forward_pre_hook(lambda module, args: sizes.append(args[0].size(1)))
    first = reader(p, hidden, raw, y, ids)
    y[:, 7] = 0
    second = reader(p, hidden, raw, y, ids)
    hook.remove()
    assert sizes == [count, count]
    assert not torch.allclose(first[:, -1], second[:, -1])


@pytest.mark.parametrize("scope", ["query", "both"])
@pytest.mark.parametrize("constant", [True, False])
def test_feature_reader_gradients_equivariance_and_full_size_limit(scope, constant):
    torch.manual_seed(22)
    p = ICLearning(max_classes=4, out_dim=4, d_model=16, num_blocks=2, nhead=2,
                    dim_feedforward=32, zero_init=False).eval()
    x = torch.randn(2, 23, 5)
    if constant:
        x.zero_()
    hidden = torch.randn(2, 23, 16)
    y = torch.arange(40).view(2, -1) % 4
    ids = torch.arange(20)[None].expand(2, -1)
    reader = FeatureReader(16, 4, (0, 1), heads=2, rank=4, scope=scope)
    for layer in reader.output.values():
        torch.nn.init.normal_(layer.weight, std=0.05)
    out = reader(p, hidden, x, y, ids)
    expected = p._icl_predictions(hidden.clone(), y)[:, 20:]
    torch.testing.assert_close(out, expected, atol=2e-5, rtol=2e-5)
    partial = torch.cat((hidden[:, :6], hidden[:, 20:]), dim=1)
    pred = reader(p, partial, x, y, ids[:, :6])
    one = reader(p, partial[:, :-2], x[:, :-2], y, ids[:, :6])
    torch.testing.assert_close(pred[:, :1], one, atol=3e-5, rtol=3e-5)
    assert torch.isfinite(reader(p, partial, x, y, ids[:, :6], uniform=True)).all()
    pred.sum().backward()
    for param in reader.parameters():
        assert param.grad is not None and param.grad.isfinite().all()
    if not constant:
        assert reader.columns[0].weight.grad.abs().sum() > 0


@torch.no_grad()
def test_metric_encoder_counts_only_k_supports_and_reproduces_subset_at_initialization():
    torch.manual_seed(98)
    model = TabICL(
        max_classes=3, embed_dim=16, col_num_blocks=2, col_nhead=2, col_num_inds=8,
        row_num_blocks=2, row_nhead=2, row_num_cls=2, icl_num_blocks=2, icl_nhead=2,
    ).eval()
    reader = FeatureReader(32, 3, (0, 1)).eval()
    config = InferenceConfig()
    config.update_from_dict({name: dict(device=torch.device("cpu"), use_amp=False, use_fa3=False, offload=False)
                             for name in ("COL_CONFIG", "ROW_CONFIG", "ICL_CONFIG")})
    x, y = torch.randn(31, 7), (torch.arange(23) % 3).float()
    observed = []
    handle = model.col_embedder.register_forward_pre_hook(lambda module, inp: observed.append(inp[0].shape[1]))
    pred = reader.logits(model, x, y, config, 3, 9, 5)
    handle.remove()
    assert observed == [9 + 8]
    ids = stratified_indices(y, 9, 5)
    mem = RowMemory.encode(model, torch.cat((x[ids], x[23:])), y[ids], config, 3)
    torch.testing.assert_close(pred, predict_rows(model.icl_predictor, mem, "full", 9, 5))
