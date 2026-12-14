"""A800 tests for support-only calibration and accounting for every deep row."""

import pytest
import torch

from tabicl._model._evidence import Votes
from tabicl._model._gate import _weights, gated_logits, split_budget
from tabicl._model._reader import ResidualReader
from tabicl._model.inference_config import InferenceConfig
from tabicl._model.tabicl import TabICL


@pytest.mark.parametrize("k", [1, 3, 19, 32, 63])
def test_gate_budget_and_disjointness(k):
    y = torch.arange(63) % 3
    ids, probes, rest = split_budget(y, k, 101)
    assert len(ids) + len(probes) == k
    assert torch.equal(torch.cat((ids, probes, rest)).sort().values, torch.arange(63))
    if k >= 3:
        assert len(y[ids].unique()) == 3


def test_gate_ignores_a_misleading_neighbor_source():
    y = torch.arange(128) % 2
    good = torch.nn.functional.one_hot(y, 2).float() * 0.98 + 0.01
    bad = good.flip(1)
    a = _weights(good.log(), Votes(bad[:, None], good[:, None]), y, 1.0)
    assert a[0] > 0.98 and a[1].abs() < 0.02
    b = _weights(bad.log(), Votes(good[:, None], bad[:, None]), y, 1.0)
    assert b[1] > 0.25


@pytest.mark.parametrize("use_reader", [True, False])
@torch.no_grad()
def test_gate_probes_have_no_direct_labels_and_independent_queries(use_reader):
    torch.manual_seed(123)
    model = TabICL(
        max_classes=3, embed_dim=16, col_num_blocks=2, col_nhead=2, col_num_inds=8,
        row_num_blocks=2, row_nhead=2, row_num_cls=2, icl_num_blocks=2, icl_nhead=2,
    ).eval()
    reader = ResidualReader(32, (0, 1), 2, 8).eval() if use_reader else None
    config = InferenceConfig()
    config.update_from_dict({name: dict(device=torch.device("cpu"), use_amp=False, use_fa3=False, offload=False)
                             for name in ("COL_CONFIG", "ROW_CONFIG", "ICL_CONFIG")})
    x, y = torch.randn(89, 5), (torch.arange(83) % 3).float()
    observed = []

    def record(module, args, kwargs):
        observed.append((args[0][0].clone(), kwargs["y_train"][0].clone()))

    handle = model.col_embedder.register_forward_pre_hook(record, with_kwargs=True)
    batch = gated_logits(model, reader, x, y, config, 3, 24, 91, 0.9)
    handle.remove()
    ids, probes, rest = split_budget(y.long(), 24, 91)
    inputs, labels = observed[0]
    expected = torch.cat((ids, rest)) if use_reader else ids
    assert len(observed) == 1 and torch.equal(labels, y[expected])
    assert torch.equal(inputs[len(labels):-6], x[probes])
    assert torch.equal(inputs[:len(labels)], x[expected])
    assert len(probes) + len(ids) == 24
    single = gated_logits(model, reader, x[:84], y, config, 3, 24, 91, 0.9)
    torch.testing.assert_close(single, batch[:1], atol=1e-5, rtol=1e-5)
