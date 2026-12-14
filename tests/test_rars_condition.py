"""Check equal travel and preserved support moments in the actual A800 environment.

    python -m pytest -q tests/test_rars_condition.py
"""

from pathlib import Path
import sys

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_condition import ARMS, KINDS, STATS, _diagnostic, candidates, filter_shift


# ---- Every conditioned arm preserves its own moment. Both signs move just as far as the control.
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("n,c", [(1, 1), (2, 2), (3, 2), (8, 11), (45, 4), (76, 1), (193, 35)])
def test_conditional_rotation(device: str, n: int, c: int) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("The A800 mirror tests require CUDA")
    rng = torch.Generator(device=device).manual_seed(n)
    x = torch.randn(n, c, device=device, dtype=torch.float64, generator=rng)
    b = x if c == 1 else F.one_hot(x.argmax(1), c).double()
    d = torch.randn(n, 33, device=device, dtype=torch.float64, generator=rng)
    arms, stats = _diagnostic(d, b, 17051)
    assert torch.isfinite(stats).all()
    torch.testing.assert_close(arms["projection"]+arms["detail"], d+d.mean(0), atol=2.e-10, rtol=1.e-9)
    for name, y in arms.items():
        torch.testing.assert_close(y.mean(0), d.mean(0), atol=2.e-10, rtol=1.e-9)
        if name.startswith("hold") or name == "projection":
            torch.testing.assert_close(b.T @ y, b.T @ d, atol=2.e-10, rtol=1.e-9)
        if name.startswith(("hold", "free")):
            torch.testing.assert_close(y.T @ y, d.T @ d, atol=2.e-10, rtol=1.e-9)
            torch.testing.assert_close((y-d).square().sum(), stats[6]*d.square().sum(), atol=2.e-10, rtol=1.e-9)
    if n > 40:
        assert stats[10] > 1.e-6 and stats[6] > 0.


# ---- Verify handling of numerical rank and lack of query-to-query access
@pytest.mark.parametrize("c", [1, 3, 15])
def test_conditional_fold_isolation(c: int) -> None:
    g = torch.Generator().manual_seed(75+c)
    k = 85
    d = torch.randn(103, 51, generator=g)
    order = torch.randperm(k, generator=g)
    score = torch.randn(len(d), c, generator=g)
    labels = torch.randn(k, c, generator=g)
    if c > 1:
        labels = F.one_hot(labels.argmax(1), c).float()
        score = score.softmax(1)
    fields = [x.clone() for x in (d, score, labels, order)]
    receipt = []
    rows = dict(candidates(d, order, labels, score, receipt))
    assert tuple(rows) == ARMS
    assert receipt[0].shape == (2, 2, len(STATS))
    for name, value in rows.items():
        assert torch.isfinite(value).all()
        if name != "filter":
            assert torch.equal(value[k:], d[k:])
    assert all(torch.equal(a, b) for a, b in zip(fields, (d, score, labels, order), strict=True))
    assert torch.equal(filter_shift(d, order, score), rows["filter"])
    assert torch.equal(rows["query"][:k], torch.zeros_like(d[:k]))
    other = score.clone()
    other[k+1:] *= .3
    changed = filter_shift(d, order, other)
    torch.testing.assert_close(rows["filter"][:k+1], changed[:k+1])
    first, second = order.tensor_split(2)
    other[first] += .5
    result = filter_shift(d, order, other)
    torch.testing.assert_close(result[second], changed[second])
    for key in KINDS:
        assert torch.isfinite(rows[key+"_projection"]).all()


def test_conditional_constant_control() -> None:
    g = torch.Generator().manual_seed(11)
    d = torch.randn(15, 8, generator=g)
    scores = torch.full((15, 1), .5)
    order = torch.arange(13)
    result = filter_shift(d, order, scores)
    torch.testing.assert_close(result[13:], d[:13].mean(0).expand(2, -1))
    with pytest.raises(ValueError):
        filter_shift(d, order*0, scores)
