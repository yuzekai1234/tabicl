"""Router symmetry, independent queries and the frozen training boundary."""

from dataclasses import replace

import pytest
import torch

from tabicl._model._context_router import ContextRouter
from tabicl._model._partition import Partition
from tabicl._model.tabicl import TabICL


@pytest.mark.parametrize("n,k", [(23, 4), (127, 32), (130, 49), (300, 78)])
def test_router_starts_at_analytic_weights_and_preserves_symmetries(n, k):
    torch.manual_seed(122)
    x, q = torch.randn(n, 5), torch.randn(17, 5)
    labels = torch.arange(n) % 3
    plan = Partition.fit(x, labels, 3, 4, k, 411, "plain")
    router = ContextRouter(8)
    start = router(plan.layout, plan.ids, q)
    torch.testing.assert_close(start, plan.layout.weights(q), rtol=1e-5, atol=1e-6)
    torch.nn.init.normal_(router.route[-1].weight)
    actual = router(plan.layout, plan.ids, q)
    torch.testing.assert_close(actual.sum(1), torch.ones(len(q)))
    torch.testing.assert_close(actual[2:3], router(plan.layout, plan.ids, q[2:3]))
    other = replace(plan.layout, index=replace(plan.layout.index, labels=(labels + 1) % 3))
    torch.testing.assert_close(actual, router(other, plan.ids, q))
    order = torch.tensor([1, 3, 2, 0])
    perm = replace(plan.layout, owner=order.argsort()[plan.layout.owner])
    torch.testing.assert_close(actual[:, order], router(perm, plan.ids[order], q))
    with pytest.raises(ValueError):
        router(plan.layout, plan.ids[:-1], q)


def test_router_gradients_do_not_enter_the_frozen_transformer():
    from scripts.train_selective import Student

    torch.manual_seed(17)
    model = TabICL(
        max_classes=3, embed_dim=16, col_num_blocks=2, col_nhead=2, col_num_inds=8, row_num_blocks=2,
        row_nhead=2, row_num_cls=2, icl_num_blocks=2, icl_nhead=2, dropout=0.,
    ).requires_grad_(False)
    router = ContextRouter(8)
    student = Student(model.icl_predictor, "reader_router", router, model).train()
    labels = (torch.arange(128) % 3).view(2, 64)
    inputs = torch.randn(2, 74, 5)
    dummy = torch.zeros(2, 74, 32)
    ids = torch.arange(16).expand(2, 16)
    pred = student(dummy, labels, ids, 31, inputs)
    assert pred.shape == (2, 10, 3)
    pred.square().mean().backward()
    assert all(p.grad is None for p in model.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in router.parameters())
    assert router.route[-1].weight.grad.norm() > 0
    with pytest.raises(ValueError):
        student(dummy, labels, ids, 31)
