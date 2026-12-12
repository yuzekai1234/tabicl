"""Check the prevalence correction and class-conditional breakdown on toy inputs."""

import importlib
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def diagnose(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("diagnose_selective")


def test_equal_priors_and_one_hot_routes_recover_single_expert(diagnose):
    logits = torch.randn(5, 4, 3)
    weights = torch.tensor([0., 1., 0., 0.]).expand(5, 4)
    local = torch.tensor([[5., 5., 5.]]).expand(4, 3)
    results = diagnose._mixtures(logits, weights, local.sum(0), local, 0.9)
    assert len(results) == 12
    for p in results.values():
        torch.testing.assert_close(p, (logits[:, 1] / 0.9).softmax(1))


def test_empty_region_class_does_not_produce_invalid_ratios(diagnose):
    local = torch.tensor([[0, 4], [3, 1]])
    result = diagnose._mixtures(torch.zeros(2, 2, 2), torch.eye(2), local.sum(0), local, 1.0)
    assert result["soft_prior"][0, 0] > .5 and result["soft_prior"][1, 0] < .5
    for p in result.values():
        torch.testing.assert_close(p.sum(1), torch.ones(2))


def test_class_breakdown_sums_to_overall_nll(diagnose):
    tr = np.array([20, 10, 1])
    local = np.array([[10, 5, 0], [10, 5, 1]])
    y = np.array([0, 0, 1])
    p = np.array([[.6, .2, .2], [.5, .3, .2], [.1, .7, .2]])
    rows = diagnose._summary(y, p, tr, local, np.full((3, 2), .5))
    assert rows[1]["auc_ovr"] == pytest.approx(1.)
    assert rows[2]["auc_ovr"] is None and rows[2]["true_loss"] is None
    assert sum(r["query_rate"] * r["true_loss"] for r in rows[:2]) == pytest.approx(
        -np.log([.6, .5, .7]).mean()
    )
