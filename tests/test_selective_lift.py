"""Check support-only cheap memory reconstruction on A800-80G-8."""

import pytest
import torch

from tabicl._model._lift import lift_keys, lifted_logits
from tabicl._model._reader import ResidualReader
from tabicl._model._selective import RowMemory, predict_rows, stratified_indices
from tabicl._model.inference_config import InferenceConfig
from tabicl._model.tabicl import TabICL


@pytest.mark.parametrize("mode", ["ridge", "local"])
@pytest.mark.parametrize("width", [3, 133])
def test_lift_exact_at_anchors_and_support_permutation(mode, width):
    torch.manual_seed(13)
    x = torch.randn(73, width)
    x[:, 0] = 1.0
    y = torch.arange(73) % 4
    ids = stratified_indices(y, 32, 11)
    keys = torch.randn(32, 16)
    result = lift_keys(x, y, ids, keys, 4, mode)
    assert result.shape == (73, 16) and torch.isfinite(result).all()
    assert torch.equal(result[ids], keys)
    order = torch.randperm(len(x))
    shuffled = lift_keys(x[order], y[order], order.argsort()[ids], keys, 4, mode)
    torch.testing.assert_close(result[order], shuffled, atol=5e-4, rtol=5e-4)


@pytest.mark.parametrize("mode", ["ridge", "local"])
@torch.no_grad()
def test_lift_uses_only_k_encoded_rows_and_independent_queries(mode):
    torch.manual_seed(98)
    model = TabICL(
        max_classes=3, embed_dim=16, col_num_blocks=2, col_nhead=2, col_num_inds=8,
        row_num_blocks=2, row_nhead=2, row_num_cls=2, icl_num_blocks=2, icl_nhead=2,
    ).eval()
    reader = ResidualReader(32, (0, 1), 2, 8).eval()
    config = InferenceConfig()
    config.update_from_dict({name: dict(device=torch.device("cpu"), use_amp=False, use_fa3=False, offload=False)
                             for name in ("COL_CONFIG", "ROW_CONFIG", "ICL_CONFIG")})
    x, y = torch.randn(31, 7), (torch.arange(23) % 3).float()
    observed = []
    handle = model.col_embedder.register_forward_pre_hook(lambda module, inp: observed.append(inp[0].shape[1]))
    pred = lifted_logits(model, reader, x, y, config, 3, 9, 5, mode)
    handle.remove()
    assert observed == [9 + 8]
    # Zero initialization of the reader must match the actual subset encoder.
    ids = stratified_indices(y, 9, 5)
    mem = RowMemory.encode(model, torch.cat((x[ids], x[23:])), y[ids], config, 3)
    torch.testing.assert_close(pred, predict_rows(model.icl_predictor, mem, "full", 9, 5))
    for proj in reader.output.values():
        torch.nn.init.normal_(proj.weight, std=0.03)
    single = lifted_logits(model, reader, x[:24], y, config, 3, 9, 5, mode)
    batch = lifted_logits(model, reader, x, y, config, 3, 9, 5, mode)
    torch.testing.assert_close(single, batch[:1], atol=1e-5, rtol=1e-5)
