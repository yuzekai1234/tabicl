"""A800: python -m pytest tests/test_selective_overlap.py."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_overlap import overlap_tree
from tabicl._model._anchor_fold import FoldGeometry, FoldPrior


# ---- Compare the actual votes and parameters, including across stream lifetimes
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("schedule", ["serial", "metric", "index"])
def test_wait_before_first_read(device, schedule):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    gen = torch.Generator(device=device).manual_seed(5441)
    x = torch.randn((1782, 17), generator=gen, device=device)
    y = torch.randint(0, 3, (len(x),), generator=gen, device=device)
    x[100::2] = x[99:-1:2].clone()

    def fit():
        return FoldPrior.fit(x[:1211], y[:1211], 3, 27, "wide", 3, (x[1211:1700], y[1211:1700]))

    reference = fit()
    with overlap_tree(schedule):
        alternate = fit()
    for original, current in zip(reference.tree.tensors(), alternate.tree.tensors(), strict=True):
        torch.testing.assert_close(original, current, rtol=0, atol=0)
    torch.testing.assert_close(reference.active, alternate.active, rtol=0, atol=0)
    torch.testing.assert_close(reference.read(x[1700:]), alternate.read(x[1700:]), rtol=0, atol=0)


def test_exit_with_unused_tree():
    before = FoldGeometry.fit
    with pytest.raises(RuntimeError, match="never consumed"):
        with overlap_tree("index"):
            x, y = torch.rand(305, 6), torch.arange(305) % 2
            FoldGeometry.fit(x, y, 2, 0, "low", 2, False)
    assert FoldGeometry.fit == before
    with pytest.raises(ValueError, match="Unknown"):
        with overlap_tree("undefined"):
            pass
