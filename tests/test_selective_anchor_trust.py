"""First-order support utility and choices independent of test examples."""

import pytest
import torch
from torch.nn import functional as F

from tabicl._model._anchor_calibration import Calibration
from tabicl._model._anchor_trust import DeletionRisk, SupportReadout, interpolate, trust_weight


def test_influence_approximates_heldout_refits():
    torch.manual_seed(35)
    data = {"deep": torch.randn(256, 3), "term": torch.randn(256, 3)}
    y = torch.randint(0, 3, (256,))
    fit = DeletionRisk.assess(data, y, ("term",))
    loss = F.cross_entropy(fit.fit.apply(data), y, reduction="none")
    assert (fit.losses >= loss - 1e-6).all() and fit.optimism.sum() > 0
    for i in range(6):
        keep = torch.arange(len(y)) != i
        reduced = {k: v[keep] for k, v in data.items()}
        refit = Calibration.fit(reduced, y[keep], ("term",))
        actual = F.cross_entropy(refit.apply(data)[i:i + 1], y[i:i + 1])
        assert abs(actual - fit.losses[i]) < .002


def test_gate_ignores_empty_extra_signals_and_rewards_real_evidence():
    torch.manual_seed(99)
    y = torch.randint(0, 3, (384,))
    terms = {"deep": torch.randn(384, 3), "nil": torch.zeros(384, 3), "real": F.one_hot(y, 3).float()}
    zero = SupportReadout.fit(terms, y, (("nil",),))
    assert zero.index == 0
    strong = SupportReadout.fit(terms, y, (("nil",), ("real",)))
    assert strong.index == 2
    for target in [zero.model, strong.model]:
        weight = torch.tensor(float(target is strong.model))
        model = interpolate(zero.model, strong.model, weight)
        torch.testing.assert_close(model.apply(terms), target.apply(terms))
    for rule in ("any", "one", "two", "soft"):
        assert trust_weight(torch.tensor(-.1), torch.tensor(.05), rule) == 0
    with pytest.raises(ValueError):
        interpolate(strong.model, zero.model, torch.tensor(0.))
