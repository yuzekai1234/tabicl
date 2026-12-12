"""Complete ties, unseen rows and collisions of the compressed integer key."""

import pytest
import torch
from torch.nn import functional as F

from tabicl._model._anchor_equality import EqualRows, equality_group


@pytest.mark.parametrize("d", [1, 5, 101])
def test_equality_dictionary_matches_brute_force(d):
    torch.manual_seed(51)
    x = torch.randn(384, d).round(decimals=1)
    x[0:129] = x[-1]
    x[:4, 0] = 0.
    y = torch.arange(len(x)) % 3
    q = torch.cat((x[:9], x[-9:], torch.randn(17, d)))
    q[:4, 0] = -0.
    index = EqualRows.build(x, y, 3, 17)
    result = index.counts(q)
    match = (x[None] == q[:, None]).all(2)
    oracle = match.float() @ F.one_hot(y, 3).float()
    torch.testing.assert_close(result, oracle)
    assert index.repeated >= 129 / 384
    alt = EqualRows.build(x, y, 3, 17, shuffle=True).counts(q)
    torch.testing.assert_close(alt.sum(1), result.sum(1))
    for mode in ("label", "density", "mass", "binary"):
        data = equality_group(result, mode)
        assert data.shape == (len(q), 3, 3) and torch.isfinite(data).all()


def test_collision_with_unseen_query_never_contributes():
    x = torch.zeros(10, 2)
    y = torch.arange(10) % 2
    index = EqualRows.build(x, y, 2, 10)
    index.coefficients.zero_()
    assert index.counts(torch.ones(7, 2)).count_nonzero() == 0
    assert index.counts(x[:1]).sum() == 10


def test_bank_collision_fails_closed(monkeypatch):
    import tabicl._model._anchor_equality as impl

    x = torch.arange(12).float().reshape(3, 4)
    monkeypatch.setattr(impl, "_fingerprint", lambda bank, _: torch.zeros(len(bank), dtype=torch.long))
    with pytest.raises(RuntimeError, match="unambiguous"):
        EqualRows.build(x, torch.arange(3), 3, 10)
