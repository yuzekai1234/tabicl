"""A800: python -m pytest tests/test_selective_branch_pairs.py."""

from dataclasses import replace
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_sorted_memory import SortedMemory, SortedPrior
from _selective_branch_pairs import PathMemory, _trace, _join, _mass, DEPTHS


def _data(d: int = 8) -> tuple:
    g = torch.Generator().manual_seed(1302)
    x = torch.randint(20, (893, d), generator=g).float()
    y = torch.randint(3, (len(x),), generator=g).float()
    return x[:503], y[:503], x[503:780], y[503:780], x[780:]


@pytest.mark.parametrize("depth", DEPTHS)
def test_join_and_occupancy_by_prefix(depth: int) -> None:
    leaf = torch.tensor([[0, 5, 255], [0, 7, 128], [0, 255, 1], [16, 255, 32]])
    y = torch.tensor([0, 1, 2])
    index = _join(leaf, depth)
    hist = _mass(leaf, y, 3, depth, True)
    assert hist.shape == (2, (1 << depth) ** 2, 3)
    for i in range(2):
        for j in range(3):
            ref = (int(leaf[i, j]) >> (8 - depth)) * (1 << depth) + (int(leaf[i + 2, j]) >> (8 - depth))
            assert index[i, j] == ref and hist[i, ref, j] == 1
    with pytest.raises(ValueError):
        _join(leaf[:3], depth)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="need CUDA"))])
def test_same_tree_predictions_and_hidden_label_masks(device: str) -> None:
    x, y, a, b, q = [v.to(device) for v in _data(5)]
    source = SortedMemory.fit(x, y, 3, 28)
    full = PathMemory.fit(source, x, y, 28)
    assert full.width == source.width + 7
    assert full.separate.sum() == 32 * len(x)
    for hist in full.pairs:
        assert hist.sum() == 16 * len(x)
    leaf = _trace(full.tree, q)
    assert int(leaf.max()) < 256
    terms = full.read(q)
    torch.testing.assert_close(terms[:, :, :source.width], source.read(q))
    torch.testing.assert_close(terms[:, :, source.width:source.width + 3], full.tree.retrieve(q))
    torch.testing.assert_close(terms[:1], full.read(q[:1]))
    for arm in ("separate", "tree"):
        partial = PathMemory.from_tree(source, full.tree, x, y, arm)
        torch.testing.assert_close(terms[:, :, :partial.width], partial.read(q))
    first = SortedPrior.fit(full, a, b, 131)
    assert len(first.tensors()) == len(full.tensors()) + 5
    held = first.order.tensor_split(2)[1]
    b[held] = (b[held] + 1) % 3
    second = SortedPrior.fit(full, a, b, 131)
    torch.testing.assert_close(first.active[held], second.active[held])
    assert not torch.allclose(first.read(q), second.read(q))


def test_invalid_size() -> None:
    x, y, *_ = _data(5)
    source = SortedMemory.fit(x, y, 3, 28)
    with pytest.raises(ValueError):
        PathMemory.fit(source, x[:40], y[:40], 28)
