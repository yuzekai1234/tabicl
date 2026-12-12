"""Checks for disjoint, query-independent scale selection and confidence."""

import pytest
import torch

from tabicl._model._calibrated import CalibratedRead, _partition, _scale_weights, _trust


def test_disjoint_and_shared_calibration():
    fit, tune, verify = _partition(832, 114, torch.device("cpu"))
    all_rows = torch.cat((fit, tune, verify))
    assert len(all_rows.unique()) == len(all_rows) == 832
    assert len(tune) == len(verify) == 104


def test_superior_scale_and_uninformative_trust():
    labels = torch.arange(1024) % 2
    confident = torch.nn.functional.one_hot(labels).float() * 0.9 + 0.05
    channels = torch.stack((1 - confident, torch.full_like(confident, 0.5), confident), dim=1).log()
    result = _scale_weights(channels, labels)
    assert result[-1] > 0.8 and result.min() >= 0
    torch.testing.assert_close(result.sum(), torch.tensor(1.0))
    prior = torch.tensor([0.5, 0.5])
    assert _trust(channels[:, 1], labels, prior) == 0
    assert _trust(channels[:, 0], labels, prior) == 0
    assert 0.4 < _trust(channels[:, 2], labels, prior) <= 0.5


@pytest.mark.parametrize("mode", ["scales", "trust", "capped"])
def test_query_invariance_and_class_permutation(mode):
    torch.manual_seed(11)
    x = torch.randn(540, 8)
    labels = (x[:, 0] + x[:, 3] > 0).long()
    logits = torch.randn(11, 2)
    query = torch.randn(11, 8)
    mem = CalibratedRead.fit(x, labels, 2, 190)
    flip = CalibratedRead.fit(x, 1 - labels, 2, 190)
    assert len(mem.index.labels) == len(x)
    pred = mem.combine(logits, query, mode, 0.9)
    other = flip.combine(logits.flip(1), query, mode, 0.9)
    torch.testing.assert_close(pred, other.flip(1))
    one = mem.combine(logits[5:6], query[5:6], mode, 0.9)
    torch.testing.assert_close(pred[5:6], one)
    assert pred.isfinite().all()
