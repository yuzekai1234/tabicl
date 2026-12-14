"""Regression checks for retrieval of support labels from all versus active rows."""

import pytest
import torch

from tabicl._model._evidence import Votes
from tabicl._model._reader import ResidualReader
from tabicl._model._selective import RowMemory, predict_rows
from tabicl._model.learning import ICLearning


def test_vote_corrects_local_information_missing_from_the_active_set():
    x = torch.tensor([[-3.0], [-2.0], [2.0], [3.0], [3.1], [-3.1]])
    y, ids = torch.tensor([0, 0, 1, 1]), torch.tensor([0, 1])
    v = Votes.read(x, y, ids, 2, (1,))
    expected = torch.tensor([[[0.25, 0.75]], [[0.75, 0.25]]])
    torch.testing.assert_close(v.complete, expected)
    torch.testing.assert_close(v.active[:, 0], torch.tensor([[0.75, 0.25]]).expand(2, 2))
    logits = v.combine(torch.zeros(2, 2), "vote")
    assert logits[0, 1] > 0 and logits[0, 0] < 0
    assert not logits[1].any()


def test_vote_has_zero_effect_when_the_reference_is_complete():
    torch.manual_seed(8)
    x = torch.randn(41, 7)
    y = torch.arange(29) % 5
    logits = torch.randn(12, 5)
    v = Votes.read(x, y, torch.arange(29), 5)
    torch.testing.assert_close(v.combine(logits, "vote"), logits)


@pytest.mark.parametrize("mode", ["shared_pool", "reader_pool", "shared_vote", "reader_vote"])
def test_evidence_is_query_independent_and_handles_absent_classes(mode):
    torch.manual_seed(8)
    p = ICLearning(max_classes=5, out_dim=5, d_model=16, num_blocks=2, nhead=2,
                    dim_feedforward=32, zero_init=False).eval()
    reader = ResidualReader(16, (0, 1), 2, 8).eval()
    y = torch.arange(29) % 5
    keys, query = torch.randn(29, 16), torch.randn(7, 16)
    support = p.prepare_repr_cache(keys[None].clone(), y[None])[0]
    memory = RowMemory(keys, support, query, y, 5, raw=torch.randn(36, 3))
    batch = predict_rows(p, memory, mode, 3, 15, reader=reader)
    memory.query = query[:1]
    memory.raw = memory.raw[:30]
    single = predict_rows(p, memory, mode, 3, 15, reader=reader)
    assert batch.shape == (7, 5) and torch.isfinite(batch).all()
    torch.testing.assert_close(single, batch[:1])
