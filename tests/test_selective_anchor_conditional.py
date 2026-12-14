"""Class symmetry, query independence and the constant readout control."""

import pytest
import torch

from tabicl._model._anchor_calibration import Calibration
from tabicl._model._anchor_conditional import MODES, gate_values, interactions


@pytest.mark.parametrize("classes", [2, 5])
def test_gates_are_row_local_and_label_symmetric(classes):
    torch.manual_seed(117)
    raw = {name: torch.randn(90, classes) for name in ("deep", "pool16", "pair8", "delta16", "pool4", "exact1")}
    perm = torch.randperm(classes)
    subset = {key: v[[17, 0]][:, perm] for key, v in raw.items()}
    full, part = gate_values(raw), gate_values(subset)
    torch.testing.assert_close({k: v[[17, 0]] for k, v in full.items()}, part)
    for mode in MODES:
        extras = interactions(raw, full, mode, .5)
        expected = {k: v[[17, 0]][:, perm] for k, v in extras.items()}
        torch.testing.assert_close(expected, interactions(subset, part, mode, .5))
    y = torch.randint(classes, (90,))
    groups = ("pair", "delta", "pool", "exact", "gate")
    head = Calibration.fit(raw, y, groups)
    assert not interactions(raw, full, "static", .5)
    empty = raw | interactions(raw, full, "joint", 0.)
    ref = Calibration.fit(empty, y, groups)
    torch.testing.assert_close(ref.apply(empty), head.apply(raw), atol=.0005, rtol=.0005)
    with pytest.raises(ValueError):
        interactions(raw, full, "unknown", .5)
