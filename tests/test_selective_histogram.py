"""Compare fused integer reductions and choices with the torch reference."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("triton")
from _selective_histogram import histogram, split, step
from tabicl._model._anchor_boost import _fixed, _split, _step


# ---- Irregular shapes, tied bins and non-power-of-two class counts
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("c,bins", [(2, 32), (2, 64), (3, 64), (7, 64), (10, 128)])
def test_integer_histograms(c: int, bins: int) -> None:
    device = "cuda"
    gen = torch.Generator(device=device).manual_seed(313)
    n, d, nodes = 3221, 9, 8
    z = torch.randint(bins, (d, n), generator=gen, device=device)
    z[0] = 0
    z[1] = z[2]
    leaf = torch.randint(nodes - 1, (n,), generator=gen, device=device)
    scores = torch.rand((2 * c, n), generator=gen, device=device)
    scores[:c] -= .5
    index = z + (leaf * bins)[None]
    expected = torch.zeros(d, nodes * bins, 2 * c, device=device, dtype=torch.int32)
    fixed = _fixed(scores, n)
    for i in range(d):
        expected[i].index_add_(0, index[i], fixed.T)
    actual = histogram(z, leaf, scores, nodes, bins)
    torch.testing.assert_close(expected.view_as(actual), actual, atol=0, rtol=0)
    args = z, leaf, scores, nodes, bins, 3., True
    axis, cut = split(*args)
    ref_axis, ref_cut = _split(*args)
    torch.testing.assert_close(axis, ref_axis)
    torch.testing.assert_close(cut, ref_cut)
    params = z.T.contiguous(), leaf, axis, cut, torch.arange(n, device=device)
    torch.testing.assert_close(step(*params), _step(*params))
