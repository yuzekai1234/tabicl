"""A800: python -m pytest tests/test_selective_fixed_teacher.py."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_dense_reader import _Block, _partition, _write
from _selective_fixed_teacher import _positions, _restricted, _subset
from study_selective_fixed_teacher import _verify
from tabicl._model._anchor_posterior import RowMessage


def _fixture() -> tuple[torch.Tensor, list[_Block], int]:
    g = torch.Generator().manual_seed(916)
    n, q = 519, 11
    hidden = torch.randn(1, n + q, 8, generator=g)
    blocks = []
    for ids in _partition(n, 10, hidden.device):
        scores = torch.randn(len(ids) + q, 3, generator=g)
        order = torch.randperm(len(ids), generator=g)
        blocks.append(_Block(ids, torch.empty(0), RowMessage(scores, len(ids), .5, fold_order=order)))
    return hidden, blocks, n


def test_identity_and_order():
    h, blocks, n = _fixture()
    ids = torch.arange(n).flip(0)
    ref = _write(blocks, h, n)
    torch.testing.assert_close(_restricted(blocks, n, ids, _subset(h, n, ids)), _subset(ref, n, ids))
    assert torch.equal(_positions(n, ids)[ids], torch.arange(n))


def test_half_and_query_isolation():
    h, blocks, n = _fixture()
    ids = torch.arange(0, n, 4).flip(0)
    x = _subset(h, n, ids)
    write = _restricted(blocks, n, ids, x)
    x[0, -1] += 5.
    blocks[1].message.scores[-1] -= 100.
    torch.testing.assert_close(_restricted(blocks, n, ids, x)[:, :-1], write[:, :-1])
    first = blocks[0]
    left, right = first.message.fold_order.tensor_split(2)
    first.message.scores[left] += 10.
    keep = torch.where(~torch.isin(ids, first.ids[left]))[0]
    assert torch.isin(ids[keep], first.ids[right]).any()
    torch.testing.assert_close(_restricted(blocks, n, ids, x)[:, keep], write[:, keep])
    with pytest.raises(ValueError):
        _restricted(blocks, n, ids[:3], _subset(h, n, ids[:3]))


@pytest.mark.parametrize("bad", [[1, 1], [-1], [3], [], [0.0]])
def test_positions_reject_invalid(bad):
    with pytest.raises(ValueError):
        _positions(3, torch.tensor(bad))


@pytest.mark.parametrize(
    "name,k,enc", [("sample_carrydual", 5, 17), ("sample_refitraw", 5, 17), ("sample_compactdual", 5, 5),
                    ("sample_fullwrite", 17, 17), ("dense", 17, 17)]
)
def test_cost(name, k, enc):
    trace = dict(
        strategy=name, probes=0, support=[k] * 12, query=[3] * 12, pairs=[k * k] * 12,
        query_pairs=[3 * k] * 12, calls=[1] * 12, summary=[0] * 12,
    )
    cost = _verify(trace, 17, 3, k)
    assert cost["updates"] == 12 * k and cost["encoded_rows"] == enc + 3
    with pytest.raises(ValueError):
        _verify(trace | dict(calls=[2] * 12), 17, 3, k)
