"""Hold neural inputs fixed. No held-half label change should affect its own write."""

from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize("k", [120, 121])
def test_masked_write(monkeypatch, k):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _selective_fold_projection import RULES, writes

    seed = 7
    g = torch.Generator().manual_seed(872)
    h = torch.randn(1, k + 32, 40, generator=g)
    z = torch.randn(k + 32, 3, generator=g)
    held, other = torch.randperm(k, generator=torch.Generator().manual_seed(seed + 143)).tensor_split(2)
    ref = dict(writes(h, z, k, seed))
    assert set(ref) == set(RULES)
    affected = z.clone()
    affected[other] *= -2
    affected[k:] += 1.
    alt = dict(writes(h, affected, k, seed))
    for name in ("same", "mean", "cov", "covmean"):
        torch.testing.assert_close(alt[name][:, held], ref[name][:, held], rtol=0., atol=0.)
    assert not torch.allclose(alt["common"][:, held], ref["common"][:, held])
    for name, value in writes(h[:, :-17], z[:-17], k, seed):
        torch.testing.assert_close(value, ref[name][:, :-17], atol=2.e-5, rtol=2.e-5)
