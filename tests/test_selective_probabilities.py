"""Aggregation can depend on the current row and fixed supports only."""

import importlib
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("audit_selective_probabilities")


def test_probability_controls_ignore_context_order_and_queries(audit):
    torch.manual_seed(635)
    logits = torch.randn(14, 4, 3)
    counts = torch.tensor([[21., 31., 1.], [18., 35., 0.], [22., 28., 3.], [10., 42., 1.]])
    prior = counts.sum(0) / counts.sum()
    mass = torch.randn(14, 4).softmax(1)
    mass = audit.route_mass(mass, "top2")
    full = audit._alternatives(logits, mass, counts, prior, .9)
    other = audit._alternatives(logits[:3].flip(1), mass[:3].flip(1), counts.flip(0), prior, .9)
    for name, probabilities in full.items():
        torch.testing.assert_close(probabilities[:3], other[name])
        torch.testing.assert_close(probabilities.sum(1), torch.ones(len(probabilities)))
    with pytest.raises(ValueError):
        audit._alternatives(logits, mass * 0.7, counts, prior, .9)


def test_absent_class_is_retained_with_undefined_class_score(audit):
    y = np.array(["a", "b", "a", "b"])
    vocab = np.array(["a", "b", "c"])
    prob = np.full((len(y), 3), 1. / 3.)
    _, by_class = audit._metrics(y, vocab, prob, vocab)
    assert np.isnan(by_class[2]["auc_ovr"]) and by_class[2]["observations"] == 0


def test_no_rare_queries_is_not_counted_as_zero_loss(audit):
    report = {"auc": .8, "tail_logloss": None}
    values = audit._deltas({}, report, report, report)
    assert np.isnan(values["d_tail_logloss"]) and np.isnan(values["vs_tail_logloss"])
    assert values["d_auc"] == 0
    with pytest.raises(ValueError, match="availability"):
        audit._deltas({}, report, dict(report, tail_logloss=.8), report)
