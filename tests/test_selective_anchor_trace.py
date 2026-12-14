"""Reject undercounting when multiple batches or contexts enter an ICL block."""

from pathlib import Path

import pytest
import torch

from tabicl._model._selective import read_context
from tabicl._model.tabicl import TabICL


def _trace(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import study_selective_anchor as study

    return study


def _head():
    model = TabICL(
        max_classes=3, embed_dim=16, col_num_blocks=2, col_nhead=2, col_num_inds=8,
        row_num_blocks=2, row_nhead=2, row_num_cls=2, icl_num_blocks=3, icl_nhead=2,
    ).eval()
    return model.icl_predictor


def test_ledger_charges_every_call_and_padded_batch(monkeypatch):
    study = _trace(monkeypatch)
    head = _head()
    ledger = study.DeepLedger(head)
    a, q = torch.randn(2, 5, 32), torch.randn(2, 7, 32)

    def run():
        return read_context(head, a, q, 3) + read_context(head, a, q, 3)

    result, stats = ledger.measure(run, extra=1)
    assert result.shape == (2, 7, 3)
    assert stats["calls"] == [4] * 3
    assert stats["support"] == [16] * 3 and stats["summary"] == [4] * 3
    assert stats["pairs"] == [100] * 3 and stats["query_pairs"] == [140] * 3
    with pytest.raises(ValueError, match="Layer count"):
        study._verify(dict(stats, strategy="duplicate"), 10, 7, 5)
    assert all(not b._forward_pre_hooks for b in head.tf_icl.blocks)


def test_ledger_single_context_and_id_order(monkeypatch):
    study = _trace(monkeypatch)
    head = _head()
    a, q = torch.randn(1, 5, 32), torch.randn(1, 7, 32)
    out, stats = study.DeepLedger(head).measure(lambda: read_context(head, a, q, 3))
    torch.testing.assert_close(out, read_context(head, a, q, 3))
    record = study._verify(dict(stats, strategy="one"), 20, 7, 5)
    assert record["fraction"] == record["query_ratio"] == .25 and record["pair_ratio"] == 1 / 16
    assert study._signature(torch.tensor([1, 3])) != study._signature(torch.tensor([3, 1]))
