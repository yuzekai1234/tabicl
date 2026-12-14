"""Quality-sensitive support budget selection uses no production queries."""

import pytest
import torch

from tabicl._model._budget import _choose, profile_budgets


def test_rule_is_conservative_for_unskilled_or_sensitive_retrieval():
    full = torch.full((32,), 0.3)
    prior = torch.full_like(full, 0.7)
    pilots = {8: full + 0.2, 12: full.clone(), 16: full.clone()}
    assert _choose(16, prior, full, pilots).active == 12
    assert _choose(16, full, full, pilots).active == 16
    pilots[12] += 0.1
    assert _choose(16, prior, full, pilots).active == 16
    pilots[8] = full - 0.01
    assert _choose(16, prior, full, pilots).active == 8


def test_profile_has_hard_caps_and_is_label_equivariant():
    torch.manual_seed(82)
    x = torch.randn(640, 6)
    y = (x[:, 1] > x[:, 3]).long()
    caps = [1, 57, 203, 401, 640, 970]
    a = profile_budgets(x, y, 2, caps, 47, 2)
    b = profile_budgets(x, 1 - y, 2, caps, 47, 2)
    for k in caps:
        assert a[k].active == b[k].active
        assert 1 <= a[k].active <= min(k, len(y))
        if 1 < k < len(y):
            assert a[k].active in {(k + 1) // 2, (3 * k + 3) // 4, k}
            assert a[k].probes == 128
            assert a[k].skill == pytest.approx(b[k].skill, abs=1e-5)
        else:
            assert a[k].probes == 0
    assert a[640].active == a[970].active == 640
    assert a[203] == profile_budgets(x, y, 2, [203], 47, 2)[203]
    with pytest.raises(ValueError):
        profile_budgets(x, y[:-1], 2, caps, 47)
