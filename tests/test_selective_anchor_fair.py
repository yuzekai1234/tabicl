"""Ensure the enhanced teacher and the zero-deep control cannot hide work."""

from pathlib import Path

import pytest
import torch


def _module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import study_selective_fair as fair

    return fair


def _trace(k, q, depth=2):
    return dict(calls=[1] * depth, support=[k] * depth, query=[q] * depth, summary=[0] * depth,
                pairs=[k * k] * depth, query_pairs=[k * q] * depth)


def test_teacher_charges_both_distinct_support_contexts(monkeypatch):
    fair = _module(monkeypatch)
    dense, cal = _trace(100, 16), _trace(80, 20)
    record = dict(n=100, q=16, k=180, role="full", probes=20, selection=25, profile="1/4")
    counts = fair._verify(record | fair._cost(dense, cal, depth=2))
    assert counts["fraction"] == 1.8 and counts["calls"] == 4
    assert counts["calibration_updates"] == 40 and counts["updates"] == 360
    assert counts["total_pairs"] == pytest.approx(1 + 8000 / 11600)
    with pytest.raises(ValueError, match="Unaccounted"):
        fair._verify(record | dense)
    only = fair._verify(record | dict(k=0, role="shallow") | fair._cost(depth=2))
    assert only["calls"] == only["state_ratio"] == only["total_pairs"] == 0


def test_shallow_control_does_not_read_deep_logits(monkeypatch):
    fair = _module(monkeypatch)
    torch.manual_seed(32)
    pair = ({"pool1": torch.randn(48, 3)}, {"pool1": torch.randn(32, 3)})
    prior = (torch.ones(48, 3), torch.ones(32, 3))
    y = torch.randint(0, 3, (48,))
    first = fair._read(pair, y, fair.POOL, 24., prior)
    pair[0]["deep"] = prior[0] * torch.nan
    pair[1]["deep"] = prior[1] * torch.nan
    torch.testing.assert_close(first, fair._read(pair, y, fair.POOL, 24., prior))
    with pytest.raises(ValueError, match="Delta"):
        fair._read(pair, y, fair.MIX, 24., prior)
