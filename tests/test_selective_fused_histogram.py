"""Explicitly compare stable integer statistics, gain ties and the next address."""

from pathlib import Path

import pytest
import torch

from tabicl._model import _anchor_boost, _anchor_graph

pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Experimental CUDA kernel")


# ---- One tree level
@pytest.mark.parametrize("n,d,nodes,bins,c", [(29, 2, 1, 32, 2), (8193, 12, 32, 128, 2), (1507, 5, 16, 128, 10)])
def test_stable_split(monkeypatch, n, d, nodes, bins, c):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _selective_fused_histogram import _advance, _histograms, _split

    g = torch.Generator(device="cuda").manual_seed(217)
    inputs = dict(generator=g, device="cuda")
    x = torch.randint(bins, (d, n), **inputs)
    x[-1] = x[0]
    leaf = torch.randint(nodes, (n,), **inputs)
    p = torch.randn(n, c, **inputs).softmax(1)
    y = torch.nn.functional.one_hot(torch.randint(c, (n,), **inputs), c).float()
    grad = torch.cat((y - p, p * (1 - p)), dim=1).T.contiguous()
    hist = _histograms(x, leaf, grad, nodes, bins)
    expected = torch.zeros((2 * c, nodes * bins), device="cuda", dtype=torch.int32)
    expected.index_add_(1, leaf * bins + x[0], _anchor_boost._fixed(grad, n))
    assert torch.equal(expected, hist[:, :, 0].flatten(1))
    for terms in (grad, torch.zeros_like(grad)):
        fast = _split(x, leaf, terms, nodes, bins, 3., True)
        ref = _anchor_boost._split(x, leaf, terms, nodes, bins, 3., True)
        assert all(torch.equal(a, b) for a, b in zip(fast, ref))
        rows = torch.arange(n, device="cuda")
        direct = _anchor_boost._step(x.T, leaf, *ref, rows)
        assert torch.equal(direct, _advance(x.T.contiguous(), leaf, *fast, rows))


def test_histogram_context_cleanup(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _selective_fused_histogram import _split, histogram_backend

    original = _anchor_graph._split
    with pytest.raises(RuntimeError, match="stop"):
        with histogram_backend(True):
            assert _anchor_graph._split is _split
            raise RuntimeError("stop")
    assert _anchor_graph._split is original


@pytest.mark.parametrize("seed", [174, 175])
def test_multiclass_repeated_digits(monkeypatch, seed):
    """Replay the two trajectories where sequential addition changed split ties."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _selective_fused_histogram import histogram_backend

    n, d, c = 24500, 180, 10
    g = torch.Generator(device="cuda").manual_seed(n)
    x = torch.randn((n, d), generator=g, device="cuda")
    y = torch.randint(c, (n,), generator=g, device="cuda")
    x[::5] = x[0].clone()

    def run(enabled: bool):
        with histogram_backend(enabled):
            return _anchor_graph.fit_graph(x, y, c, seed, (4, 12, 32), 8, 128, 16, 16384, 3., .30, stable=True)

    first, second = run(False), run(True)
    for left, right in zip(first.tensors(), second.tensors()):
        torch.testing.assert_close(left, right, rtol=0, atol=0)

# ---- Public opt-in, without any monkeypatch
@pytest.mark.parametrize("c", [2, 3, 7, 10])
def test_explicit_histogram_fit(c):
    g = torch.Generator(device="cuda").manual_seed(184)
    x = torch.randn((2151, 23), device="cuda", generator=g)
    y = torch.randint(c, (len(x),), device="cuda", generator=g)
    methods = (_anchor_graph._split, _anchor_graph._step)
    a = _anchor_graph.fit_graph(x, y, c, 33, (2, 6), 5, 64, stable=True)
    b = _anchor_graph.fit_graph(x, y, c, 33, (2, 6), 5, 64, stable=True, fused_histogram=True)
    assert methods == (_anchor_graph._split, _anchor_graph._step)
    for ref, actual in zip(a.tensors(), b.tensors()):
        torch.testing.assert_close(actual, ref, atol=0, rtol=0)
    with pytest.raises(ValueError, match="stable fit"):
        _anchor_graph.fit_graph(x, y, c, 33, fused_histogram=True)
    with pytest.raises(ValueError, match="stable fit"):
        _anchor_graph.fit_graph(x.cpu(), y.cpu(), c, 33, stable=True, fused_histogram=True)
