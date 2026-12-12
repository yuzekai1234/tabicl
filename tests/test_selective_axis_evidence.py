"""The support-only diagnostic must generalize to a separate set of probe labels."""

import math
from dataclasses import astuple

import pytest
import torch

from tabicl._model._axis_evidence import _split, axis_evidence


def test_axis_probe_honesty():
    """Labels on confirmation rows must not change the proposed feature or screening score."""
    gen = torch.Generator().manual_seed(787)
    x = torch.randn(4096, 6, generator=gen)
    y = ((x[:, 4] * 16).sin() > 0).long()
    fit, hold = _split(len(x), 91, x.device, 600)
    assert torch.unique(torch.cat((fit, hold))).numel() == len(x)
    initial = axis_evidence(x, y, 2, 91, probes=600)
    assert initial.column == 4 and initial.detail > 5 * initial.detail_se
    assert initial.incremental > 0 and initial.margin > 0
    y[hold] = 1 - y[hold]
    changed = axis_evidence(x, y, 2, 91, probes=600)
    assert changed.column == 4 and initial.screen == changed.screen
    assert changed.detail < 0 and changed.margin < 0


def test_constant_axis_has_no_detail():
    x = torch.ones(512, 1)
    y = torch.arange(512) % 7
    report = axis_evidence(x, y, 7, 0)
    assert all(map(math.isfinite, astuple(report)))
    assert report.detail == pytest.approx(0., abs=1e-6)
    assert report.tie_rate == 1 and report.incremental == pytest.approx(0., abs=1e-6)


def test_small_table_rejected():
    with pytest.raises(ValueError, match="128"):
        axis_evidence(torch.ones(96, 2), torch.arange(96) % 2, 2, seed=0)
