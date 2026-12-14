"""Independent attention and entropy-descent checks, on A800 in tabicl.

    python -m pytest -q tests/test_rars_mirror.py
"""

from math import sqrt
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_mirror_attention import COLUMNS, augmented, categorical, continuous, step


# ---- Compare to the actual categorical distribution over all selected keys
@pytest.mark.parametrize("m", [1, 2, 8, 33, 100])
def test_mirror_original_scale(m: int) -> None:
    rng = torch.Generator().manual_seed(100+m)
    q = torch.randn(1, 3, 17, 16, dtype=torch.float64, generator=rng)
    k = torch.randn(1, 3, 12, 16, dtype=torch.float64, generator=rng)
    v = torch.randn(k.shape, dtype=q.dtype, generator=rng)
    t = torch.nn.functional.normalize(torch.randn(17, m, dtype=q.dtype, generator=rng), dim=-1)
    y = torch.nn.functional.normalize(torch.randn(12, m, dtype=q.dtype, generator=rng), dim=-1)
    a = q @ k.mT/sqrt(q.size(-1))
    p = a.softmax(-1)
    residual = t-p @ y
    new = (a+residual @ y.T).softmax(-1)
    raw, mu = augmented(q, k, v, y, torch.zeros_like(residual))
    actual, trace = step(q, k, v, y, t, "label")
    torch.testing.assert_close(raw, p @ v)
    torch.testing.assert_close(mu, p @ y)
    torch.testing.assert_close(actual, new @ v)
    assert trace.shape == (3, 2, len(COLUMNS))
    first = .5*residual.square().sum(-1)
    after = .5*(t-new @ y).square().sum(-1)
    change = ((new-p)*(new.log()-p.log())).sum(-1)
    remainder = .5*((new-p) @ y).square().sum(-1)
    torch.testing.assert_close(after-first, remainder-change)
    assert (after <= first+1.e-11).all()
    assert trace[..., COLUMNS.index("above_1e_minus5")].max() == 0.
    assert trace[..., COLUMNS.index("extra")].unique().item() == 8*((m+7)//8)
    rev = step(q, k, v, y, t, "reverse")[0]
    torch.testing.assert_close(rev, (a-residual @ y.T).softmax(-1) @ v)


# ---- Check intervention scope, information visibility and invariances
@pytest.mark.parametrize("adapter", ["class", "real"])
def test_mirror_alignment(adapter: str) -> None:
    rng = torch.Generator().manual_seed(88)
    n, k = 23, 9
    data = torch.randn(n, 5, generator=rng)
    q, key, v = [torch.randn(1, 2, length, 16, generator=rng) for length in (n, k, k)]
    if adapter == "class":
        label, target = categorical(data[:k].argmax(1), data.softmax(1))
    else:
        label, target = continuous(data[:k, 1], data)
    assert target.norm(dim=-1).max() <= 1.000001
    torch.testing.assert_close(label.norm(dim=-1), torch.ones(k))
    raw = step(q, key, v, label, target, "pad")[0]
    torch.testing.assert_close(raw, step(q, key, v, label, target, "field_pad")[0])
    active = step(q, key, v, label, target, "label")[0]
    query = step(q, key, v, label, target, "query")[0]
    support = step(q, key, v, label, target, "support")[0]
    torch.testing.assert_close(active[:, :, k:], query[:, :, k:])
    torch.testing.assert_close(active[:, :, :k], support[:, :, :k])
    torch.testing.assert_close(raw[:, :, :k], query[:, :, :k])
    torch.testing.assert_close(raw[:, :, k:], support[:, :, k:])
    for name in ("uniform", "field", "label"):
        whole = step(q, key, v, label, target, name)[0]
        part = step(q[:, :, :k+1], key, v, label, target[:k+1], name)[0]
        torch.testing.assert_close(whole[:, :, :k+1], part)
    perm = torch.randperm(k, generator=rng)
    shuffled = step(q, key[:, :, perm], v[:, :, perm], label[perm], target, "label")[0]
    torch.testing.assert_close(active, shuffled)
    with pytest.raises(ValueError):
        step(q, key, v, label[:-1], target, "label")
    with pytest.raises(ValueError):
        step(q, key, v, label, target, "bad")
