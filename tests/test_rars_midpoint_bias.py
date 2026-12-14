"""Compare a single padded SDPA to explicit logits in the frozen A800 environment.

    python -m pytest -q tests/test_rars_midpoint_bias.py
"""

from math import sqrt
from pathlib import Path
import sys
from unittest.mock import patch

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_midpoint_bias import PLANS, bias, factors
from _rars_mirror_attention import categorical, continuous, step


# ---- Test a true residual decomposition and count actual attention calls
@pytest.mark.parametrize("width", [2, 4, 11, 35, 100, 0])
def test_midpoint_bias(width: int) -> None:
    rng = torch.Generator().manual_seed(929+width)
    h, d, k, n = 2, 16, 13, 23
    q, key, v = [torch.randn(1, h, size, d, dtype=torch.float64, generator=rng) for size in (n, k, k)]
    data = torch.randn(n, max(width, 2), generator=rng)
    if width:
        y, t = categorical(data[:k].argmax(1), data.softmax(1))
    else:
        y, t = continuous(data[:k, 0], data)
    y, t = y.double(), t.double()
    saved = [a.clone() for a in (q, key, v, y, t)]
    raw = q @ key.mT / sqrt(d)
    extra = 8*((y.size(1)+7)//8)
    shifts, outputs = {}, {}
    fn = torch.nn.functional.scaled_dot_product_attention
    for action in {a for _, a in PLANS.values()}:
        with patch("torch.nn.functional.scaled_dot_product_attention", wraps=fn) as sdpa:
            out, cost = bias(q, key, v, y, t, action)
        assert sdpa.call_count == 1
        assert cost == (h, n, k, d, extra, 4*h*n*k*extra)
        e, marker = factors(y, t, action)
        b = e @ marker.T
        direct = (raw+b).softmax(-1) @ v
        torch.testing.assert_close(out, direct)
        shifts[action] = b
        outputs[action] = out
    torch.testing.assert_close(shifts["uniform"], shifts["fitted"]+shifts["error"])
    torch.testing.assert_close(shifts["uniform"], shifts["query"]+shifts["support"])
    torch.testing.assert_close(shifts["uniform"], -shifts["reverse"])
    torch.testing.assert_close(shifts["uniform"], (t-y.mean(0)) @ y.T)
    torch.testing.assert_close(outputs["pad"], raw.softmax(-1) @ v)
    torch.testing.assert_close(outputs["uniform"], step(q, key, v, y, t, "uniform")[0], rtol=0., atol=0.)
    torch.testing.assert_close(outputs["uniform"][..., k:, :], outputs["query"][..., k:, :])
    torch.testing.assert_close(outputs["uniform"][..., :k, :], outputs["support"][..., :k, :])
    torch.testing.assert_close(shifts["shuffled"].sort(1).values, shifts["uniform"].sort(1).values)
    assert all(torch.equal(a, b) for a, b in zip(saved, (q, key, v, y, t), strict=True))


# ---- The location of every real key is fixed. Never pad by extra keys.
def test_midpoint_rejects_invalid() -> None:
    x = torch.ones(21, 2)
    q = torch.ones(1, 2, 21, 8)
    with pytest.raises(ValueError):
        factors(x, x, "uniform")
    with pytest.raises(ValueError):
        factors(x[:9], x[:, :1], "uniform")
    with pytest.raises(ValueError):
        factors(x[:9], x, "typo")
    with pytest.raises(ValueError):
        bias(q, q[:, :, :9], q[:, :, :9], x[:10], x, "pad")
