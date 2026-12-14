"""Check same-class support swaps and systematic rounding."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from _selective_quota_swaps import exchange, systematic


@pytest.mark.parametrize("k", [7, 73, 144, 238])
def test_preserve_real_support_quotas(k: int) -> None:
    g = torch.Generator().manual_seed(128)
    y = torch.randint(3, (251,), generator=g)
    y[0] = 3
    chosen = torch.arange(k)
    codes = torch.randint(8, (251, 7), generator=g)
    new, trajectory = exchange(y, chosen, codes, 8, 5, 7, 24)
    rounded = systematic(y, chosen, codes[:, 0], 13, 5)
    for ids in (new, rounded):
        assert ids.unique().numel() == len(ids) == k
        assert ids.min() >= 0 and ids.max() < len(y)
        torch.testing.assert_close(torch.bincount(y[ids], minlength=5), torch.bincount(y[chosen], minlength=5))
    assert (trajectory[1:] <= trajectory[:-1]).all()
    if k == 73:
        assert trajectory[-1] < .8 * trajectory[0]


def test_exhausted_and_unrepresented_classes() -> None:
    y = torch.tensor([0, 1, 0, 1])
    chosen = torch.tensor([0, 2])
    new, trajectory = exchange(y, chosen, torch.arange(4)[:, None], 4, 2, 203, 4)
    torch.testing.assert_close(new, chosen)
    assert trajectory.max() == 0
