"""Single support graph with additional query-only keys."""

from pathlib import Path

import pytest
import torch

from tabicl._model._anchor_projection import ActiveTrace, projected_logits
from tabicl._model._selective import read_context
from tabicl._model.tabicl import TabICL


def _setup(depth):
    torch.manual_seed(950)
    head = TabICL(
        max_classes=3, embed_dim=16, col_num_blocks=2, col_nhead=2, col_num_inds=8, row_num_blocks=2,
        row_nhead=2, row_num_cls=2, icl_num_blocks=depth, icl_nhead=2, zero_init=False,
    ).eval().icl_predictor
    x = torch.randn(1, 55, 32)
    query = torch.randn(1, 14, 32)
    ids = torch.randperm(55)[:19].sort().values
    return head, x, query, ids


@pytest.mark.parametrize("depth", [1, 3])
def test_holdout_states_never_recur(depth):
    head, x, query, ids = _setup(depth)
    layers = tuple(range(depth))
    expected = read_context(head, x[:, ids], query, 3)
    control = projected_logits(head, x, ids, query, 3, layers, "split")
    torch.testing.assert_close(control, expected, atol=1e-5, rtol=1e-5)
    updates = []

    def remember(module, args, kwargs, result):
        if kwargs.get("train_size") is not None:
            updates.append(result[0] if isinstance(result, tuple) else result)

    listener = head.tf_icl.blocks[-1].register_forward_hook(remember, with_kwargs=True)
    try:
        output = projected_logits(head, x, ids, query, 3, layers, "residual")
        other = x.roll(1, dims=1)
        other[:, ids] = x[:, ids]
        altered = projected_logits(head, other, ids, query, 3, layers, "residual")
        torch.testing.assert_close(updates[0], updates[1], atol=0, rtol=0)
        assert updates[0].size(1) == len(ids)
        assert (output - altered).abs().max() > 1e-6
    finally:
        listener.remove()
    if depth == 1:
        ref = read_context(head, x, query, 3)
        torch.testing.assert_close(output, ref, atol=1e-5, rtol=1e-5)
    short = projected_logits(head, x, ids, query[:, :1], 3, layers, "residual")
    torch.testing.assert_close(short, output[:, :1], atol=1e-5, rtol=1e-5)


def test_active_projection_centers_and_rejects_duplicate_ids():
    _, x, _, ids = _setup(3)
    fit = ActiveTrace.fit(x[0], ids)
    assert fit.right.shape == (32, 19) and fit.left.shape == (36, 32)
    torch.testing.assert_close(fit.transfer(torch.ones(19, 4)), torch.ones(36, 4))
    torch.testing.assert_close(fit.estimate(x[0, ids], "residual"), fit.other)
    with pytest.raises(ValueError):
        ActiveTrace.fit(x[0], ids.repeat(2))


def test_projection_ledger_rejects_unreported_query_pairs(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from study_selective_projection import _measure, _verify

    head, x, query, ids = _setup(3)
    _, record = _measure(head, lambda: projected_logits(head, x, ids, query, 3, (0,)), 55, 19, 14)
    record["strategy"] = "sample_first"
    cost = _verify(record, 55, 14, 19)
    assert cost["calls"] == 4 and cost["updates"] == 57 and cost["projected"] == 36
    assert cost["total_pairs"] == pytest.approx((19 * 19 * 3 + 14 * (55 + 19 + 19)) / (3 * 69 * 55))
    record["query_pairs"][0] = 14 * 19
    with pytest.raises(ValueError):
        _verify(record, 55, 14, 19)
