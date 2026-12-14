"""Audit shallow IVF candidates independently from support tokens in deep ICL."""

import pytest
import torch

from tabicl._model._anchor_ivf import InvertedBank, _pack, neighbor_groups
from tabicl._model._metric import MetricMemory
from tabicl._model._routed_search import nearest_keys


@pytest.mark.parametrize("tile", [1, 8, 32])
def test_pack_unbalanced_lists_and_preserve_every_hit(tile):
    hits = torch.tensor([[0, 13], [13, 4], [13, 7], [13, 0], [7, 13], [4, 13], [13, 1]])
    lists, query, inverse = _pack(hits, 17, tile)
    assert torch.equal(lists[inverse // tile], hits.flatten())
    assert torch.equal(query.flatten()[inverse], torch.arange(len(hits)).repeat_interleave(2))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="GPU validation"))])
@pytest.mark.parametrize("n", [11, 64, 2031, 2064])
def test_bounded_ivf_equals_explicit_search_within_candidates(device, n):
    torch.manual_seed(476)
    x, query = torch.randn(n, 11, device=device), torch.randn(33, 11, device=device)
    y = torch.arange(n, device=device) % 3
    metric = MetricMemory.fit(x, y, 3, 17, steps=2)
    index = InvertedBank.build(metric, 27, 64)
    z = ((query - metric.mean) / metric.scale).clamp(-6, 6)
    exhaustive = nearest_keys(metric.bank, z, 64, 1 << 17, precision=metric.precision)
    assert torch.equal(index.ids[torch.isfinite(index.bias)].sort().values, torch.arange(n, device=device))
    result = index.search(query, probes=len(index.ids))
    # Equidistant rows may break ties differently across GEMM kernels.
    def distances(rows):
        return ((z[:, None] - metric.bank[rows]).square() * metric.precision).sum(2)

    torch.testing.assert_close(distances(result), distances(exhaustive), rtol=1e-5, atol=2e-5)
    assert (result.sort(1).values.diff(dim=1) > 0).all()
    trial = index.search(query, probes=2, tile=8)
    groups = (z @ index.centers.T * 2 + index.norm).topk(min(2, len(index.ids)), dim=1).indices
    allowed = index.ids[groups].flatten(1)
    scores = distances(allowed).masked_fill(~torch.isfinite(index.bias[groups].flatten(1)), torch.inf)
    expected = scores.topk(min(64, n), largest=False, dim=1).values
    torch.testing.assert_close(distances(trial), expected, rtol=1e-5, atol=2e-5)
    single = index.search(query[[1, 7]], probes=2)
    torch.testing.assert_close(distances(trial)[[1, 7]], distances(trial.index_copy(
        0, torch.tensor([1, 7], device=device), single,
    ))[[1, 7]], rtol=1e-5, atol=2e-5)
    assert neighbor_groups(trial, y, 3).shape == (33, 3, 4)


def test_inverted_bank_extreme_ties_and_padding():
    x, y = torch.ones(1398, 5), torch.arange(1398) % 3
    index = InvertedBank.build(MetricMemory.fit(x, y, 3, 7, steps=0), 82, 32)
    rows = index.search(x[:9], k=64, probes=1)
    assert (rows.sort(1).values.diff(dim=1) > 0).all()
    assert torch.isfinite(neighbor_groups(rows, y, 3)).all()
    with pytest.raises(ValueError, match="Incompatible"):
        index.search(x[:3], tile=0)
