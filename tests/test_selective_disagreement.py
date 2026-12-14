"""Test the orthogonal intervention and the training-only norm adjustment."""

from pathlib import Path

import pytest
import torch

from tabicl._model._anchor_posterior import Pullback


@pytest.mark.parametrize("classes", [2, 3, 8])
def test_orthogonal_signals(monkeypatch, classes):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _selective_disagreement import RULES, family_signals, writes

    n, k = 450, 352
    g = torch.Generator().manual_seed(193)
    h = torch.randn(n, 32, generator=g)
    names = ("deep", "pool1", "pool4", "pair8", "exact1", "exact16", "tree3")
    design = torch.randn(n, classes, len(names), generator=g)
    design -= design.mean(1, keepdim=True)
    weight = torch.randn(len(names), generator=g)
    signals = family_signals(design, names, weight)
    scores = design @ weight
    torch.testing.assert_close(signals.sum(2), scores)
    w = Pullback.fit(h[:k], scores[:k]).read
    updates = dict(writes(h, scores, signals, design * weight, k, 170))
    assert tuple(updates) == RULES
    for key in ("small", "family", "large", "reverse", "scale", "probability", "confidence", "shuffle"):
        leaked = (updates[key] - updates["base"]) @ w
        assert leaked.abs().max() < 1e-4
    other = dict(writes(h[:360], scores[:360], signals[:360], design[:360] * weight, k, 170))
    for mode, update in updates.items():
        torch.testing.assert_close(update[:360], other[mode], rtol=1e-4, atol=1e-4)
    null = dict(writes(h, scores * 0, signals * 0, design * 0, k, 170))
    assert all(not torch.count_nonzero(value) for value in null.values())
