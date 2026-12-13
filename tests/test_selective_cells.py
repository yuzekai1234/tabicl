"""A800: python -m pytest tests/test_selective_cells.py."""

from pathlib import Path
import sys

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_cells import CellMemory, _operator, _permute, _pool, _rank, _solve
from _selective_key_memory import KeyMemory


def _data(device: str = "cpu") -> tuple:
    g = torch.Generator(device=device).manual_seed(17)
    x = torch.randint(0, 6, (64, 4), device=device, generator=g).float()
    y = torch.randint(0, 3, (64,), device=device, generator=g)
    return x, y, KeyMemory.fit(x, y, 4)


def test_coupled_solution_matches_primal() -> None:
    ids = torch.tensor([[0, 0, 2, 3, 0, 0], [0, 1, 0, 0, 1, 1]])
    target = torch.tensor([[1., -1., 0.], [-1., 1., 0.], [0., 0., 0.]], dtype=torch.float64).repeat(2, 1)
    cells = F.one_hot(ids, len(target)).double()
    a = cells.transpose(0, 1).reshape(len(target), -1)
    penalty = a.sum(0) + 4.
    d = penalty.reciprocal().view(*ids.shape, 1)
    expected = torch.linalg.solve(a.T @ a + torch.diag(penalty), a.T @ target)
    actual, residual = _solve(target, ids, d)
    torch.testing.assert_close(actual.flatten(0, 1), expected)
    torch.testing.assert_close(_operator(target, ids, d), target + (a / penalty) @ a.T @ target)
    assert float(residual.max()) < 1.e-7


def test_breaking_incidence_preserves_counts() -> None:
    x, y, keys = _data()
    ids = _rank(keys, x)
    other = _permute(ids, y, 17)
    assert not torch.equal(ids, other)
    assert torch.equal(_pool(F.one_hot(y, 4).float(), other, torch.ones(*ids.shape, 1)), keys.counts)
    aa = CellMemory.fit(keys, x, y, "joint", 17)
    bb = CellMemory.fit(keys, x, y, "broken", 17)
    assert not torch.allclose(aa.weights, bb.weights)
    torch.testing.assert_close(aa.read(x)[:, :, :-2], bb.read(x)[:, :, :-2])


@pytest.mark.parametrize("mode", ["joint", "independent", "broken"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="need CUDA"))])
def test_batch_invariance_and_missing(mode: str, device: str) -> None:
    x, y, keys = _data(device)
    read = CellMemory.fit(keys, x, y, mode, 311)
    q = torch.cat((x[:8], x[:1] + 20))
    values = read.read(q)
    assert torch.isfinite(values).all()
    assert values.shape == (9, 4, read.width)
    torch.testing.assert_close(values[-1], torch.zeros_like(values[-1]))
    torch.testing.assert_close(values, torch.cat([read.read(row) for row in q.split(2)]))
    if mode != "independent":
        assert read.relative.max() < .002


def test_repeated_rows_and_one_field() -> None:
    x = torch.ones(100, 1)
    y = torch.arange(100) % 2
    mem = CellMemory.fit(KeyMemory.fit(x, y, 2), x, y, "joint", 17)
    assert not mem.read(x).count_nonzero()
    with pytest.raises(ValueError):
        _solve(x, x, x)
