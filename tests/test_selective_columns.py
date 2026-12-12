"""Restricted row encoding must preserve the exact active and query states."""

import pytest
import torch

from tabicl._model._column_memory import _reconstruct, _sketch, column_memory, matched_column_logits
from tabicl._model._lift import lifted_logits
from tabicl._model._reader import ResidualReader
from tabicl._model._selective import RowMemory, read_context, stratified_indices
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


@torch.no_grad()
def test_matched_proxy_cancellation(table):
    """For a replicated memory every reader correction vanishes, even with a biased surrogate."""
    model, x, y, config = table
    reader = ResidualReader(32, (0, 1), 2, 8).eval()
    for layer in [*reader.output.values(), *reader.route.values()]:
        torch.nn.init.normal_(layer.weight, std=0.06)
    m = RowMemory.encode(model, x, y, config, 2)
    p = model.icl_predictor
    ids = torch.arange(9)
    pairs = (m.support[ids][None], m.keys[ids][None])
    biased = [torch.randn_like(v).repeat(1, 3, 1) for v in pairs]
    logits = reader(p, *biased, m.query[None], ids[None], exact_active=pairs)
    ref = read_context(p, pairs[0], m.query[None], 2)
    torch.testing.assert_close(logits[:, :, :2], ref, atol=1e-5, rtol=1e-5)
    biased[1][:, 9:] = torch.randn_like(biased[1][:, 9:])
    other = reader(p, *biased, m.query[None], ids[None], exact_active=pairs)
    assert not torch.allclose(other, logits)
    with pytest.raises(ValueError):
        reader(p, *biased, m.query[None], ids[None], exact_active=(pairs[0][:, :2], pairs[1]))


@torch.no_grad()
def test_proxy_zero_init_keeps_exact_active_trajectory(table):
    """Before the residual is learned the proxy cannot affect even a single output."""
    model, x, y, config = table
    reader = ResidualReader(32, (0, 1), 2, 8).eval()
    ids = stratified_indices(y.long(), 13, 9)
    p = model.icl_predictor
    m = RowMemory.encode(model, x, y, config, 2)
    ref = read_context(p, m.support[ids][None], m.query[None], 2)[0]
    got = matched_column_logits(model, reader, x, y, ids, config, 2)
    torch.testing.assert_close(got, ref, atol=2e-5, rtol=2e-5)
    sub = RowMemory.encode(model, torch.cat((x[ids], x[len(y):])), y[ids], config, 2)
    ref = read_context(p, sub.support[None], sub.query[None], 2)[0]
    got = lifted_logits(model, reader, x, y, config, 2, len(ids), 9, "matched")
    torch.testing.assert_close(got, ref, atol=2e-5, rtol=2e-5)
