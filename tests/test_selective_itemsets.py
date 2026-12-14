"""A800: python -m pytest tests/test_selective_itemsets.py."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_itemsets import Interaction, _active, _hits, STEPS
from _selective_shallow_flops import ReaderMeter


# ---- A parity interaction with exactly null one-way and pairwise effects
def test_third_order_lift_without_feature_selection_on_outcome():
    z = torch.cartesian_prod(*[torch.arange(2)] * 5).float()
    x = z.repeat(80, 1)
    y = x[:, :3].sum(1).long() % 2
    query = z[:, :3].sum(1).long() % 2
    first = Interaction.fit(x, y, 2, 91, 2)
    higher = Interaction.fit(x, y, 2, 91, 3)
    shuffled = Interaction.fit(x, y, 2, 91, 3, shuffle=True)
    assert first.read(z).abs().max() < .01
    logits = higher.read(z)
    assert logits.shape == (len(z), 2, len(STEPS))
    assert (logits[:, :, -1].argmax(1) == query).all()
    assert all(torch.equal(a, b) for a, b in zip(higher.terms, shuffled.terms))
    assert shuffled.read(z).abs().mean() < logits.abs().mean()
    torch.testing.assert_close(torch.cat([higher.read(v) for v in z.split(7)]), logits)
    for item in higher.terms:
        assert ((item[:, 1:] - item[:, :-1]) > 0).all()
        assert (higher.columns[item].sort(1).values.diff(dim=1) > 0).all()


def test_cost_and_observed_addresses():
    rng = torch.Generator().manual_seed(177)
    x = torch.randint(3, (1200, 12), generator=rng).float()
    y = torch.randint(3, (1200,), generator=rng)
    meter = ReaderMeter()
    with meter.phase("prepare"):
        bank = Interaction.fit(x, y, 3, 47, 4)
    with meter.phase("query"):
        values = bank.read(x[:17])
    assert values.shape == (17, 3, len(STEPS))
    bill = meter.report()["stages"]
    width = sum(map(len, bank.terms))
    assert bill["query"]["matmul"] == 2 * 17 * width * 3 * len(STEPS)
    assert bill["prepare"]["matmul"] >= 4 * 1200 * width * 3 * STEPS[-1]
    new = x[:1] + 99.
    z = _active(new, bank.columns, bank.levels)
    assert not any(_hits(z, group).any() for group in bank.terms)
    empty = Interaction.fit(torch.randn_like(x), y, 3, 47, 3)
    assert empty.read(new).shape == (1, 3, 0)
    with pytest.raises(ValueError):
        Interaction.fit(x, y, 3, 47, 5)
