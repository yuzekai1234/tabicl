"""Self exclusion and residual values in probe-error retrieval."""

import pytest
import torch
from torch.nn import functional as F

from tabicl._model._anchor_probe import ProbeMemory


@pytest.mark.parametrize("unit", [True, False])
@pytest.mark.parametrize("mismatch", [True, False])
def test_query_has_no_access_to_its_own_label(unit, mismatch):
    torch.manual_seed(501)
    keys, scores = torch.randn(80, 9), torch.randn(80, 4)
    y = torch.arange(80) % 4
    keys[1:10] = keys[0]
    a = ProbeMemory.build(keys, scores, y, unit)
    before = a.terms("probe", mismatch=mismatch)
    y[7] = 2
    b = ProbeMemory.build(keys, scores, y, unit)
    after = b.terms("probe", mismatch=mismatch)
    for tag in before:
        torch.testing.assert_close(before[tag][7], after[tag][7])
    assert not torch.allclose(before["probevote256"], after["probevote256"])
    assert torch.isfinite(after["proberes256"]).all()


def test_log_ratios_and_query_independence():
    torch.manual_seed(67)
    keys, scores, y = torch.randn(57, 4), torch.randn(57, 3), torch.arange(57) % 3
    query = torch.randn(18, 4)
    bank = ProbeMemory.build(keys, scores, y, False)
    predicted = bank.terms("test", query)
    neighbors = (query[:, None] - keys[None]).square().sum(2).topk(16, largest=False).indices
    actual = F.one_hot(y[neighbors], 3).sum(1)
    expected = scores.softmax(1)[neighbors].sum(1)
    ratio = torch.log(actual + 1 / 3) - torch.log(expected + 1 / 3)
    torch.testing.assert_close(ratio - ratio.mean(1, keepdim=True), predicted["testres16"])
    single = bank.terms("test", query[:1])
    for tag, value in predicted.items():
        torch.testing.assert_close(value[:1], single[tag])
    with pytest.raises(ValueError):
        bank.terms("test", query, (8, 4))
