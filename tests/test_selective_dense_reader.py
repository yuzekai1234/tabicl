"""A800: python -m pytest tests/test_selective_dense_reader.py."""

from pathlib import Path
import sys

import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_dense_reader import _Block, _join, _partition, _write
from study_selective_dense_reader import _traces
from tabicl._model._anchor_posterior import RowMessage


@pytest.mark.parametrize("n", [8, 31, 2049])
def test_restore_order(n):
    g = torch.Generator().manual_seed(27)
    q = 11
    x = torch.randn(n + q, 3, 3, generator=g)
    groups = _partition(n, 102, x.device)
    assert sum(map(len, groups)) == n
    chunks = [(ids, torch.cat((x[ids], x[n:] + i))) for i, ids in enumerate(groups)]
    actual = _join(n, q, chunks)
    torch.testing.assert_close(actual[:n], x[:n], rtol=0, atol=0)
    torch.testing.assert_close(actual[n:], x[n:] + 1.5)
    with pytest.raises(ValueError):
        _join(n, q, chunks[:-1] + chunks[:1])


def test_write_isolated_queries_and_support_groups():
    g = torch.Generator().manual_seed(271)
    n, q = 421, 5
    h = torch.randn(1, n + q, 8, generator=g)
    blocks = []
    for ids in _partition(n, 14, h.device):
        z = torch.randn(len(ids) + q, 3, generator=g)
        order = torch.randperm(len(ids), generator=g)
        blocks.append(_Block(ids, torch.empty(0), RowMessage(z, len(ids), .5, fold_order=order)))
    update = _write(blocks, h, n)
    h[:, -1] += 10.
    for b in blocks:
        b.message.scores[-1] += 4.
    torch.testing.assert_close(_write(blocks, h, n)[:, :-1], update[:, :-1])
    first = blocks[0]
    left, right = first.message.fold_order.tensor_split(2)
    first.message.scores[left] += 40.
    changed = _write(blocks, h, n)
    keep = torch.cat([first.ids[right], *[b.ids for b in blocks[1:]]])
    torch.testing.assert_close(changed[:, keep], update[:, keep])


def test_all_teacher_keys_charged():
    ident = dict(strategy="sample_fullwrite", trial=17, dataset="data", split="0", policy="single", profile="1/4")
    table = pd.DataFrame([dict(**ident, n=17, k=17, q=3)])
    entry = dict(
        **ident, probes=0, selection=5, role="full", indices="a" * 64,
        support=[17] * 12, query=[3] * 12, pairs=[289] * 12, query_pairs=[51] * 12,
        calls=[1] * 12, summary=[0] * 12,
    )
    data = _traces(table, [entry])
    assert data.updates.item() == 17 * 12 and data.selected.item() == 5
    with pytest.raises(ValueError):
        _traces(table.assign(k=5), [entry])
    with pytest.raises(ValueError):
        _traces(table, [entry | {"calls": [2] * 12}])
