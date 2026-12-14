"""Check the sealed single-observation recipe against every internal control on A800."""

import pytest
import torch

from _rars_spline_kernel import MAIN, extract
from _rars_spline_selected import measurement


# ---- Identity of observations and charges
@pytest.mark.parametrize("c", [0, 2, 18])
def test_frozen_and_development_match(c: int) -> None:
    gen = torch.Generator().manual_seed(815)
    x, q = [torch.randn(n, 9, generator=gen) for n in (57, 30)]
    y = torch.arange(57)%c if c else x[:, 0].sin()
    ref = {}
    readings = extract(x, y, q, c, 765, ref)
    for mode in MAIN:
        key = "mixed" if mode == "replace" else mode
        costs = {}
        obs = measurement(x, y, q, c, 765, mode, costs)
        assert torch.equal(obs, readings[key])
        assert costs["columns"] == ref["columns"]
        for tag in ("matmul", "eig_est", "solve", "penalty"):
            assert costs["local"][tag] == ref[key][tag]
        assert set(costs) == {"columns", "local"}


def test_reject_hidden_candidate() -> None:
    x = torch.ones(2, 1)
    with pytest.raises(ValueError):
        measurement(x, x[:, 0], x, 0, 1, "duplicate", {})
