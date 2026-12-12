"""Exact rank and neighbor reuse, including uncommon ties and short banks."""

import pytest
import torch

from tabicl._model._anchor_calibration import RetrievalCalibration, _rank_terms
from tabicl._model._anchor_index import EvidenceIndex, WindowIndex
from tabicl._model._anchor_order import ConditionalOrder


@pytest.mark.parametrize("columns", [(0,), (2, 0), (1, 1)])
@pytest.mark.parametrize("n", [1, 3, 25, 321])
def test_parallel_order_matches_reference_at_ties_and_unseen_values(columns, n):
    torch.manual_seed(64)
    bank = torch.randint(5, (n, 4)).float()
    query = torch.cat((bank[:10], torch.randn(51, 4) * 2 + 2))
    y = torch.arange(n) % 4
    index = WindowIndex.build(bank, y, 4, columns)
    if len(columns) == 1:
        ref = _rank_terms(bank, y, query, 4, columns[0])
    else:
        order = ConditionalOrder(*columns, 1., 1.)
        ref = order.terms(bank, y, query, 4)
    result = index.logits(query)
    torch.testing.assert_close(result, torch.stack(list(ref.values()), -1), rtol=0, atol=1e-6)
    torch.testing.assert_close(result[[3, 6]], index.logits(query[[3, 6]]))


@pytest.mark.parametrize("n", [8, 41, 321])
def test_compiled_class_counts_against_separate_windows(n):
    torch.manual_seed(317)
    x, q = torch.randn(n, 5), torch.randn(19, 5)
    y, scores = torch.arange(n) % 3, torch.randn(len(q), 3)
    ids = torch.arange(n // 2)
    probes = torch.arange(n - 3, n)
    base = RetrievalCalibration.fit(x, y, 3, ids, probes, 48, 0, True)
    result = EvidenceIndex.build(base, None).terms(q, scores)
    source = base.terms(q, scores)
    for key, value in result.items():
        torch.testing.assert_close(value, source[key])
    with pytest.raises(ValueError):
        EvidenceIndex.build(base, None).terms(q, scores[:, :2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="A800 exact lookup test")
def test_compiled_gpu_preserves_tied_neighborhoods_and_labels():
    torch.manual_seed(648)
    x, q = torch.randint(5, (2193, 5), device="cuda").float(), torch.randint(5, (160, 5), device="cuda").float()
    y = torch.arange(len(x), device="cuda") % 3
    ids = torch.arange(400, device="cuda")
    probes = torch.arange(400, 587, device="cuda")
    base = RetrievalCalibration.fit(x, y, 3, ids, probes, 21, 4, False)
    order = ConditionalOrder(3, 4, .03, .08)
    model = EvidenceIndex.build(base, order)
    scores = torch.randn(len(q), 3, device="cuda")
    values = model.terms(q, scores)
    source = base.terms(q, scores) | order.terms(x, y, q, 3)
    for key, value in values.items():
        torch.testing.assert_close(value, source[key])
