"""A800: python -m pytest tests/test_selective_write_sources.py."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from study_selective_write_sources import RETAIN, _capture, _recalibrate, _sources
from tabicl._model._anchor_fold import FoldPrior


# ---- No query pooling, no own vote in the written posterior
def _scores(x, y):
    with _capture() as banks:
        prior = FoldPrior.fit(x[:921], y[:921], 3, 4001, "wide", 2, (x[921:1222], y[921:1222]))
    got = _recalibrate(banks[0], prior.order, x[1222:])
    torch.testing.assert_close(got["complete"], prior.read(x[921:], 301), rtol=0, atol=0)
    return got


def test_paired_channel_isolation():
    gen = torch.Generator().manual_seed(510)
    x = torch.randn(1279, 7, generator=gen)
    y = torch.randint(0, 3, (len(x),), generator=gen)
    x[920:930] = x[0]
    base = _scores(x, y)
    changed = y.clone()
    changed[921] = (changed[921] + 1) % 3
    other = _scores(x, changed)
    altered = x.clone()
    altered[-2:] += 90
    test = _scores(altered, y)
    assert set(base) == set(RETAIN)
    for key in base:
        assert base[key].shape == (358, 3) and torch.isfinite(base[key]).all()
        torch.testing.assert_close(base[key][0], other[key][0], rtol=0, atol=0)
        torch.testing.assert_close(base[key][:-2], test[key][:-2], rtol=0, atol=0)
    assert not torch.allclose(base["lookup"], base["trees"])


def test_source_sizes_and_labels():
    pairs = list(_sources(1021, 331, 55, torch.device("cpu")))
    one, two, permuted = pairs
    assert [len(z[1]) for z in pairs] == [331, 662, 1021]
    assert torch.isin(one[1], two[1]).all()
    assert all(torch.equal(x, y) and torch.all(x[1:] > x[:-1]) for _, x, y in (one, two))
    assert torch.equal(permuted[1], permuted[2].sort().values)
    assert not torch.equal(permuted[1], permuted[2])
    with pytest.raises(ValueError):
        list(_sources(10, 7, 42, torch.device("cpu")))
    with pytest.raises(RuntimeError, match="one bank"):
        with _capture():
            pass
