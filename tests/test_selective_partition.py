"""One-view context counts and sparse execution must agree with dense routing."""

import pytest
import torch

from tabicl._model._partition import Partition, route_mass
from tabicl._model.inference_config import InferenceConfig
from tabicl._model.tabicl import TabICL


@pytest.mark.parametrize("allocation", ["plain", "cover", "exchange"])
def test_sparse_execution_evaluates_each_live_pair_once(allocation):
    torch.manual_seed(712)
    model = TabICL(
        max_classes=3, embed_dim=16, col_num_blocks=2, col_nhead=2, col_num_inds=8, row_num_blocks=2,
        row_nhead=2, row_num_cls=2, icl_num_blocks=2, icl_nhead=2,
    ).eval()
    config = InferenceConfig()
    config.update_from_dict({name: dict(device=torch.device("cpu"), use_amp=False, use_fa3=False, offload=False)
                             for name in ("COL_CONFIG", "ROW_CONFIG", "ICL_CONFIG")})
    x, y = torch.randn(92, 5), (torch.arange(81) % 3).float()
    train, query = x[:len(y)], x[len(y):]
    part = Partition.fit(train, y, 3, 4, 20, 719, allocation)
    assert part.ids.numel() == 80
    assert part.storage_bytes >= part.ids.numel() * 8 + train.numel() * 4
    outputs = part.candidates(model, x, y, config, 3)
    caches = part.prefill(model, train, y, config, 3)
    for policy in ("soft", "hard", "top2", "mass90", "uniform"):
        times = []

        def record(module, args, kwargs):
            support = kwargs["y_train"]
            assert support.shape == (1, 20)
            times.append(args[0].size(1) - support.size(1))

        hook = model.col_embedder.register_forward_pre_hook(record, with_kwargs=True)
        logits, weights = part.predict(model, query, config, 3, policy, train, y)
        hook.remove()
        assert sum(times) == weights.count_nonzero().item()
        assert len(times) == int(weights.any(0).sum())
        expected = (outputs * weights[..., None]).sum(1)
        torch.testing.assert_close(logits, expected, atol=2e-5, rtol=2e-5)
        cached, _ = part.predict(model, query, config, 3, policy, caches=caches)
        torch.testing.assert_close(cached, expected, atol=2e-5, rtol=2e-5)
        first, _ = part.predict(model, query[:1], config, 3, policy, caches=caches)
        torch.testing.assert_close(first, expected[:1], atol=2e-5, rtol=2e-5)
    with pytest.raises(ValueError):
        part.predict(model, query, config, 3, "soft", caches=caches[:-1])


def test_route_mass_row_independent_and_pure():
    w = torch.tensor([[0.95, 0.02, 0.03], [0.45, 0.15, 0.40], [0.78, 0.15, 0.07]])
    original = w.clone()
    mass = route_mass(w, "mass90")
    assert mass.count_nonzero(dim=1).tolist() == [1, 3, 2]
    assert torch.equal(route_mass(w, "hard").argmax(1), w.argmax(1))
    for policy in ("soft", "hard", "top2", "mass90", "uniform"):
        torch.testing.assert_close(route_mass(w, policy).sum(1), torch.ones(3))
        torch.testing.assert_close(route_mass(w[1:2], policy), route_mass(w, policy)[1:2])
    assert torch.equal(w, original)
    with pytest.raises(ValueError):
        route_mass(w, "unknown")
