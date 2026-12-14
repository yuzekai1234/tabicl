"""A800: python -m pytest tests/test_selective_leaf_newton.py."""

from pathlib import Path
import sys

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_leaf_newton import _Sparse, _corrections, _leaves, _step
from study_selective_write_sources import _capture
from tabicl._model._anchor_fold import FoldPrior


# ---- Compare the matrix-free solver against a dense Hessian only in this tiny fixture
@pytest.mark.parametrize("c", [2, 4])
def test_sparse_newton(c):
    g = torch.Generator().manual_seed(23)
    n, m, ridge = 32, 11, 3.
    ids = torch.stack([torch.randint(5, (n,), generator=g), 5 + torch.randint(5, (n,), generator=g)], 1)
    labels = torch.randint(c, (n,), generator=g)
    z = torch.randn(n, c, generator=g).double()
    weights = torch.rand(n, generator=g).double() + .1
    design = _Sparse.make(ids, m)
    dense = F.one_hot(ids, m).sum(1).double()
    torch.testing.assert_close(design.transpose(z), dense.T @ z)
    p = z.softmax(1)
    grad = dense.T @ (weights[:, None] * (F.one_hot(labels, c).double() - p))
    cov = torch.diag_embed(p) - p[:, :, None] * p[:, None, :]
    hessian = torch.einsum("nb,nc,nde,n->bdce", dense, dense, cov, weights).reshape(m * c, m * c)
    exact = torch.linalg.solve(hessian + torch.eye(m * c).double() * ridge, grad.flatten()).view(m, c)
    result = _step(design, z, labels, weights, ridge, 48)
    torch.testing.assert_close(exact, result, rtol=1e-8, atol=1e-9)
    with pytest.raises(ValueError):
        _step(design, z, labels, weights, 0.)


def test_leaf_lookup_and_exclusion():
    g = torch.Generator().manual_seed(978)
    x = torch.randn(1048, 12, generator=g)
    y = torch.randint(3, (1048,), generator=g)

    def fit(labels):
        with _capture() as banks:
            model = FoldPrior.fit(x[:690], labels[:690], 3, 51, "wide", 2, (x[690:909], labels[690:909]))
        tree = model.tree.complete
        test = x[909:]
        votes = tree.tables.flatten(0, 1)[_leaves(tree, test)].sum(1) + tree.bias
        torch.testing.assert_close(votes, tree.retrieve(test)[..., -1])
        return _corrections(banks[0], model.order, test)

    base = fit(y)
    y[698] = (y[698] + 1) % 3
    other = fit(y)
    for key in base:
        assert base[key].shape == (358, 3)
        assert torch.isfinite(base[key]).all() and base[key].abs().max() > 0
        torch.testing.assert_close(base[key][8], other[key][8], atol=0., rtol=0.)
