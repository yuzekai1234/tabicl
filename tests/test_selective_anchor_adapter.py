"""The sparse adapter never adds active tokens or reads query labels."""

from pathlib import Path

import pytest
import torch

from tabicl._model._anchor_adapter import AnchorAdapter, anchor_logits, representation_loss
from tabicl._model._selective import read_context
from tabicl._model._transport import _gather
from tabicl._model.tabicl import TabICL


def _fixture():
    torch.manual_seed(134)
    head = TabICL(
        max_classes=3, embed_dim=16, col_num_blocks=2, col_nhead=2, col_num_inds=8, row_num_blocks=2,
        row_nhead=2, row_num_cls=2, icl_num_blocks=2, icl_nhead=2, dropout=0.,
    ).eval().icl_predictor
    for block in head.tf_icl.blocks:
        torch.nn.init.xavier_normal_(block.attn.out_proj.weight)
    head.requires_grad_(False)
    rows = torch.randn(2, 138, 32)
    y = torch.randint(3, (2, 128))
    ids = torch.stack((torch.arange(32), torch.arange(90, 122)))
    raw = torch.randn(2, 138, 11)
    return head, rows, y, ids, raw


@pytest.mark.parametrize("source", ["keys", "raw"])
def test_initial_prediction_matches_selected_real_rows(source):
    head, rows, y, ids, raw = _fixture()
    module = AnchorAdapter(32, width=12, geometry=source)
    result, selected = anchor_logits(head, module, rows, y, ids, 17, raw, 1)
    keys = rows[:, :128] + head.y_encoder(y.float())
    expected = read_context(head, _gather(keys, ids), rows[:, 128:], 3)
    torch.testing.assert_close(result, expected)
    assert selected.shape == (2, 32, 32)
    result.square().mean().backward()
    assert module.output.weight.grad.abs().sum() > 0
    assert not any(p.grad is None or not torch.isfinite(p.grad).all() for p in module.parameters())
    assert all(p.grad is None for p in head.parameters())


def test_state_alignment_and_query_independence(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from train_selective_anchor import FrozenPrefix

    head, rows, y, ids, raw = _fixture()
    prefix = FrozenPrefix(head, 2)
    assert not any(p.requires_grad for p in prefix.parameters())
    reference = prefix(rows, y, ids)
    module = AnchorAdapter(32, 16)
    torch.nn.init.normal_(module.output.weight, std=.02)
    result, selected = anchor_logits(head, module, rows, y, ids, 23, raw, 2)
    assert representation_loss(selected, reference) > 0
    rows[:, -1] += torch.randn_like(rows[:, -1]) * 500
    changed, same = anchor_logits(head, module, rows, y, ids, 23, raw, 2)
    torch.testing.assert_close(changed[:, :-1], result[:, :-1])
    torch.testing.assert_close(same, selected)
    torch.testing.assert_close(reference, prefix(rows, y, ids))
    ids = torch.arange(128).expand(2, -1)
    full, states = anchor_logits(head, module, rows, y, ids, 21, raw, 2)
    assert torch.isfinite(full).all()
    torch.testing.assert_close(states, prefix(rows, y, ids), rtol=1e-5, atol=2e-5)


def test_empty_neighborhoods_and_controls():
    head, rows, y, ids, raw = _fixture()
    module = AnchorAdapter(32, 16, "raw")
    torch.nn.init.normal_(module.output.weight, std=.1)
    ids = torch.arange(126).expand(2, -1)
    info = module.prepare(head, rows[:, :128], y, ids, 23, raw[:, :128])
    empty = info.counts == 1.
    assert empty.any()
    for mode in ("all", "count", "features", "labels", "global"):
        assert torch.equal(module(info, mode)[empty], info.active[empty])
    with pytest.raises(ValueError):
        module.prepare(head, rows[:, :128], y, ids, 23, raw)


def test_relative_limit_and_removed_output_label_signal():
    head, rows, y, ids, raw = _fixture()
    module = AnchorAdapter(32, 16, "raw", feature_only=True, relative_limit=.10)
    torch.nn.init.normal_(module.output.weight, std=2.)
    data = module.prepare(head, rows[:, :128], y, ids, 19, raw[:, :128])
    corrected = module(data)
    assert ((corrected - data.active).norm(dim=-1) <= .10001 * data.active.norm(dim=-1)).all()
    data.label_mean.normal_(0., 100)
    data.scalars[..., 3:5] = torch.randn_like(data.scalars[..., 3:5])
    torch.testing.assert_close(corrected, module(data))
