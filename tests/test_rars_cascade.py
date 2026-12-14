"""Test the Q/K double-difference identity and scaled attention controls on A800."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_cascade import WIDE, _replay, products
from tabicl._model.attention import bounded_sdpa


def _data() -> tuple[dict, torch.Tensor]:
    rng = torch.Generator().manual_seed(13)
    donors = {s: (torch.randn(1, 3, 15, 8, generator=rng), torch.randn(1, 3, 11, 8, generator=rng))
              for s in ("off", "old", "neg")}
    return donors, torch.randn(1, 3, 11, 8, generator=rng)


@pytest.mark.parametrize("op", sorted(WIDE))
def test_projected_attention_equals_explicit_signed_products(op: str) -> None:
    donors, v = _data()
    (q, k), (a, b), (c, d) = donors.values()
    score = lambda x, y: x @ y.transpose(-1, -2)
    basic = score(q, k)
    cross = .25*score(a-c, b-d)
    expected = {
        "zero": basic, "wide_pp": score(a, b),
        "even": .5*(score(a, b)+score(c, d)), "mismatch": .5*(score(a, d)+score(c, b)),
        "mid": .25*score(a+c, b+d), "added": basic+cross, "removed": basic-cross,
    }[op]
    u, t = products(op, (q, k), (a, b), (c, d))
    torch.testing.assert_close(score(u, t), expected)
    weights = (expected / q.size(-1)**.5).softmax(-1)
    torch.testing.assert_close(_replay(op, donors, v, bounded_sdpa, 2), weights @ v)


def test_recipient_support_and_query_switches() -> None:
    donors, v = _data()
    cases = {name: _replay(name, donors, v, bounded_sdpa, 0)
             for name in ("split0", "split1", "from_query", "from_support")}
    for tag, group in (("split0", "off"), ("split1", "old")):
        torch.testing.assert_close(cases[tag], bounded_sdpa(*donors[group], v))
    k = v.size(-2)
    for tag, a, b in (("from_query", "split0", "split1"), ("from_support", "split1", "split0")):
        torch.testing.assert_close(cases[tag][:, :, :k], cases[a][:, :, :k])
        torch.testing.assert_close(cases[tag][:, :, k:], cases[b][:, :, k:])
