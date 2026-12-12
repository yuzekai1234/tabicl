"""Check isolated support blocks, cross-group update timing and absence of query leakage."""

import pytest
import torch

from tabicl._model._query_messages import MESSAGES, message_logits
from tabicl._model._selective import read_context
from tabicl._model.tabicl import TabICL


def _model():
    return TabICL(
        max_classes=4, embed_dim=16, col_num_blocks=2, col_nhead=2, col_num_inds=8,
        row_num_blocks=2, row_nhead=2, row_num_cls=2, icl_num_blocks=4, icl_nhead=2,
    ).eval().icl_predictor


@pytest.mark.parametrize("groups", [1, 3])
def test_prediction_reference_and_independent_queries(groups):
    torch.manual_seed(434)
    predictor = _model()
    support, queries = torch.randn(groups, 35, 32), torch.randn(groups, 8, 32)
    weights = torch.randn(8, groups).softmax(1)
    result = message_logits(predictor, support, queries, weights, 3)
    raw = read_context(predictor, support, queries, 3)
    expected = (raw * weights.T[..., None]).sum(0)
    torch.testing.assert_close(result["independent"], expected, atol=2e-6, rtol=1e-5)
    subset = message_logits(predictor, support, queries[:, :2], weights[:2], 3)
    for key in MESSAGES:
        torch.testing.assert_close(result[key][:2], subset[key], atol=2e-6, rtol=1e-5)
        if groups == 1:
            torch.testing.assert_close(result[key], expected, atol=2e-6, rtol=1e-5)


def test_permutation_and_zero_weight():
    torch.manual_seed(164)
    predictor = _model()
    support, queries = torch.randn(2, 21, 32), torch.randn(2, 5, 32)
    weights = torch.tensor([[0., 1.]]).repeat(5, 1)
    result = message_logits(predictor, support, queries, weights, 3)
    flipped = message_logits(predictor, support.flip(0), queries.flip(0), weights.flip(1), 3)
    for key in MESSAGES:
        torch.testing.assert_close(result[key], flipped[key], atol=2e-6, rtol=1e-5)
        if not key.startswith("joint"):
            torch.testing.assert_close(result[key], result["independent"], atol=2e-6, rtol=1e-5)
    with pytest.raises(ValueError, match="aligned"):
        message_logits(predictor, support, queries, weights[:2], 3)
