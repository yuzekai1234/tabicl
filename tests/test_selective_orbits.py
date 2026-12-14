"""A800: python -m pytest tests/test_selective_orbits.py."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_orbits import Alphabet, OrbitMemory, _groups, _keys


def _cases() -> tuple:
    rng = torch.Generator().manual_seed(91)
    x = torch.cat((
        torch.randint(5, (491, 7), generator=rng),
        torch.randint(4, (491, 3), generator=rng),
        torch.randn(491, 8, generator=rng),
    ), 1)
    y = torch.randint(4, (491,), generator=rng).long()
    return x, y, 74


def test_collision_profiles_are_invariant_and_rank_aware():
    values = torch.arange(7.).expand(5, -1).contiguous()
    group = Alphabet.fit(torch.arange(5), values, 7, False)
    x = torch.tensor([[2, 1, 1, 2, 0], [2, 2, 0, 1, 1], [1, 1, 2, 3, 3], [0, 0, 1, 4, 4],
                      [0, 0, 0, 1, 2], [0, 0, 0, -3, 2]]).float()
    keys = group.address(x)
    assert torch.equal(keys[:, 0], keys[:, 1]) and torch.equal(keys[:, 2], keys[:, 1])
    assert keys[0, 2] == keys[0, 3] and keys[2, 2] != keys[2, 3]
    assert keys[0, 2] != keys[0, 4] and keys[1, 2] == keys[1, 4] and (keys[:, -1] == -1).all()


@pytest.mark.parametrize("active_only", [True, False])
@pytest.mark.parametrize("scramble", [True, False])
def test_same_fold_leakage_and_explicit_matching(active_only, scramble):
    x, y, k = _cases()
    held = torch.arange(1, k, 2)
    def fit(z):
        return OrbitMemory.fit(x, z, 4, k, 445, active_only=active_only, scramble=scramble)
    bank = fit(y)
    assert bank.width == 6 and len(bank.tensors()) == 13
    assert [v for v, *_ in _groups(x)] == [5, 4]
    modified = y.clone()
    modified[len(y) - k + held] = (y[len(y) - k + held] + 1) % 4
    torch.testing.assert_close(bank.training(held), fit(modified).training(held))
    ids = torch.arange(len(x))
    ok = ~torch.isin(ids, len(x) - k + held)
    if active_only:
        ok[:len(x) - k] = False
    keys = _keys(bank.groups, x)
    output = bank.training(held)
    for j in range(bank.width):
        for i in range(6):
            match = (keys[j] == keys[j, i - k]) & ok & (ids != len(x) - k + i)
            counts = torch.bincount(y[match], minlength=4).float()
            ref = torch.log1p(counts / (4 * bank.prior))
            torch.testing.assert_close(output[i, :, j], ref - ref.mean())
    q = x[[3, 4, 221]].clone()
    q[1] = -200
    assert torch.count_nonzero(bank.read(q)[1]) == 0
    torch.testing.assert_close(bank.read(q)[:1], bank.read(q[:1]))


def test_size_check_and_no_discrete_group():
    x = torch.arange(5200.).view(-1, 1).expand(-1, 5).contiguous()
    x[:4096] = x[:4096] % 4
    bank = OrbitMemory.fit(x, torch.arange(len(x)) % 2, 2, 277, 42)
    assert bank.training(torch.arange(11)).shape == (277, 2, 0)
    assert bank.read(x[:5]).shape == (5, 2, 0)
    with pytest.raises(ValueError):
        OrbitMemory.fit(x, torch.zeros(len(x)), 2, len(x), 42)


def test_int64_pack_limit_and_scramble_control():
    x = torch.arange(32.).view(1, -1).expand(128, -1).contiguous()
    a = Alphabet.fit(torch.arange(128), x, 11, False)
    b = Alphabet.fit(torch.arange(128), x, 11, True)
    data = x.T.contiguous()
    assert a.address(data).min() >= 0 and a.address(data)[1].eq(1).all()
    assert (b.address(data)[1] > 1).all()
