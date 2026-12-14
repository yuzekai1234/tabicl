"""Controls for bounded, tree-free regression on A800.

    python -m pytest -q tests/test_rars_regression_reader.py
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_reg_data import Table, Task, seed_for
from _rars_reg_kernels import _blocks
from _rars_reg_model import Frozen, select_rows
from _rars_reg_reader import _combine
from _rars_reg_sources import evaluate_sources
from _rars_reg_run import read_result, write_result
from report_rars_regression import _reader_costs
from study_rars_reg_reader import BLOCK_SIZE, _coordinates, _routes, predict_blocks, read, trial


# ---- Verify routing independent of query order, including ties
@pytest.mark.parametrize("n", [97, 128, 135, 136, 200, 913, 8191])
def test_block_coverage(n):
    rng = torch.Generator().manual_seed(17)
    x = torch.randint(0, 15, (n, 2), generator=rng).float()
    q = torch.randint(-3, 20, (128, 2), generator=rng).float()
    direction = torch.tensor([1., 0.])
    target = [(a, b) for a, b in _blocks(x, q, direction, size=100) if len(b)]
    observed = list(_routes(x, q, direction, size=100))
    assert len(target) == len(observed)
    for (tr, te), (a, b) in zip(target, observed, strict=True):
        assert torch.equal(tr, a) and torch.equal(te, b)
        assert len(a) <= 135
    all_queries = torch.cat([ids for _, ids in observed])
    assert torch.equal(all_queries.sort().values, torch.arange(len(q)))


def test_midrank_and_missing_levels():
    x = torch.tensor([[1.], [2.], [2.], [4.]])
    q = torch.tensor([[0.], [2.], [3.], [6.]])
    a, b = _coordinates(x, q, torch.ones(1))
    np.testing.assert_allclose(a[:, 0], [.25, 1., 1., 1.75])
    np.testing.assert_allclose(b[:, 0], [0., 1., 1.5, 2.])


def _table(n: int = 129) -> Table:
    rng = np.random.default_rng(42)
    a, b = rng.normal(size=(2, n + 23))
    y = (a * b + (a > 0) + .1 * rng.normal(size=len(a)))[:n]
    b[::7] = np.nan
    frame = pd.DataFrame({"a": a, "b": b, "c": pd.Categorical(rng.choice(list("abcd"), len(a)))})
    return Table(frame.iloc[:n].copy(), y, frame.iloc[n:].copy())


# ---- No-forest means exactly removing four estimates
@pytest.mark.skipif(not torch.cuda.is_available(), reason="A800 required")
def test_tree_ablation_uses_same_sources_and_scores():
    table = _table()
    seed = 17
    ids = select_rows(table.y, 33, seed)
    omitted = np.setdiff1d(np.arange(len(table.y)), ids)
    original, _ = evaluate_sources(table, omitted, ids, seed, "cuda")
    reduced = read(table, ids, seed, reader="no_tree")
    trees = {"boost64", "boost224", "boost768", "extra"}
    assert set(original) - reduced.weights.keys() == trees
    candidates = torch.stack([v for k, v in original.items() if k not in trees], 1)
    labels = torch.as_tensor(table.y[ids], device="cuda")
    expected, weights = _combine(candidates, labels, reduced.order)
    torch.testing.assert_close(reduced.scores, expected, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(list(reduced.weights.values()), weights.cpu().numpy(), atol=1e-9)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="A800 required")
def test_block_folds_query_isolation_and_search_charge(monkeypatch):
    def forbid(*args, **kwargs):
        raise AssertionError("Unexpected tree ensemble")

    monkeypatch.setattr("_rars_reg_sources._trees", forbid)
    monkeypatch.setattr("catboost.CatBoostRegressor.fit", forbid)
    monkeypatch.setattr("sklearn.ensemble.ExtraTreesRegressor.fit", forbid)
    table = _table(n=3 * BLOCK_SIZE)
    ids = select_rows(table.y, (len(table.y) + 3) // 4, 73)
    base = read(table, ids, 73)
    first = base.order.tensor_split(2)[0].cpu().numpy()
    labels = table.y.copy()
    labels[ids[first]] += 5.
    changed = read(Table(table.x, labels, table.query), ids, 73)
    selected = torch.as_tensor(first, device="cuda")
    torch.testing.assert_close(base.scores[selected], changed.scores[selected], rtol=1e-10, atol=1e-10)
    q = table.query.copy()
    q.iloc[1:, 0] += 1e3
    alternative = read(Table(table.x, table.y, q), ids, 73)
    np.testing.assert_allclose(base.refit[:1], alternative.refit[:1], rtol=1e-8, atol=1e-9)
    work = Counter()
    for stage in base.costs.values():
        work.update(stage)
    assert work["l1"] > 0 and work["triangular"] > 0
    assert not work["extra_nodes"] and not work["boost_hist_proxy"]
    # Two top-k searches per source. One on the complement, one on the full table.
    targets = len(ids) + 2 * len(table.query)
    assert 0 < work["topk_items"] <= 2 * targets * (1.35 * BLOCK_SIZE)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="A800 required")
def test_block_api_has_identical_single_pass_prediction(tmp_path):
    table = _table()
    task = Task("tune", "example", "val", len(table.y))
    engine = Frozen()
    seed = seed_for(task.name, task.split, 17)
    p = predict_blocks(engine, table, seed)
    (_, result), = trial(engine, table, task, "17", ["single"], reader="blocks")
    np.testing.assert_allclose(p, result.means["ours"], rtol=1e-6)
    path = tmp_path / "draw.npz"
    write_result(path, dict(n=len(table.y), q=len(p), requested=1), result)
    _, archive = read_result(path)
    bill = _reader_costs(archive, "ours")
    assert bill["matmul"] == sum(archive.bills["ours"][k] for k in ("reader", "write"))
    assert bill["l1"] > _reader_costs(archive, "no_refit")["l1"] > 0
    assert _reader_costs(archive, "subset")["l1"] == 0
