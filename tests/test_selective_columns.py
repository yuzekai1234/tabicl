"""Restricted row encoding must preserve the exact active and query states."""

import pytest
import torch

from tabicl._model._column_memory import _reconstruct, _sketch, column_memory
from tabicl._model._selective import RowMemory
from tabicl._model.inference_config import InferenceConfig
from tabicl._model.tabicl import TabICL


@pytest.fixture
def table():
    """Small nonzero model, two classes and tied columns."""
    torch.manual_seed(449)
    model = TabICL(
        max_classes=3, embed_dim=16, col_num_blocks=2, col_nhead=2, col_num_inds=8,
        row_num_blocks=2, row_nhead=2, row_num_cls=2, icl_num_blocks=2, icl_nhead=2,
    ).eval()
    config = InferenceConfig()
    config.update_from_dict({name: dict(device=torch.device("cpu"), use_amp=False, use_fa3=False, offload=False)
                             for name in ("COL_CONFIG", "ROW_CONFIG", "ICL_CONFIG")})
    x, y = torch.randn(48, 9), (torch.arange(41) % 2).float()
    x[:, 1] = 0
    return model, x, y, config


@pytest.mark.parametrize("mode", ["columns", "cls"])
@torch.no_grad()
def test_restricted_row_count_and_parity(table, mode):
    model, x, y, config = table
    ids = torch.randperm(len(y))[:17]
    ref = RowMemory.encode(model, x, y, config, 2)
    calls = []
    hook = model.row_interactor.register_forward_hook(lambda _m, args, _o: calls.append(args[0].size(1)))
    try:
        memory = column_memory(model, x, y, ids, config, 2, mode)
    finally:
        hook.remove()
    assert calls == [len(ids) + len(x) - len(y)]
    assert memory.keys.isfinite().all()
    torch.testing.assert_close(memory.keys[ids], ref.keys[ids], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(memory.support[ids], ref.support[ids], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(memory.query, ref.query, atol=2e-5, rtol=2e-5)
    # Other queries are not allowed to affect the memory or first query.
    test = column_memory(model, x[:len(y) + 1], y, ids, config, 2, mode)
    torch.testing.assert_close(test.query, memory.query[:1], atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(test.keys, memory.keys, atol=1e-4, rtol=1e-4)
    all_ids = torch.randperm(len(y))
    dense = column_memory(model, x, y, all_ids, config, 2, mode)
    torch.testing.assert_close(dense.keys, ref.keys, atol=2e-5, rtol=2e-5)
    with pytest.raises(ValueError):
        column_memory(model, x, y, torch.tensor([0, len(y)]), config, 2, mode)


@torch.no_grad()
def test_fixed_sketch_and_primal_fit(table):
    model, x, y, config = table
    cells = model.col_embedder(x[None], y_train=y[None], mgr_config=config.COL_CONFIG)[0, :len(y)]
    z = _sketch(model, cells, "columns", x.device, False, width=8)
    assert z.shape == (len(y), 8)
    torch.testing.assert_close(z, _sketch(model, cells, "columns", x.device, False, width=8))
    ids = torch.arange(25)
    rows = torch.randn(25, 32)
    keys = _reconstruct(z, y, ids, rows, 2)
    assert keys.shape == (len(y), rows.size(1)) and keys.isfinite().all()
    torch.testing.assert_close(keys[ids], rows)
