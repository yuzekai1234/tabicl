"""Verify prior adjustment in the class space."""

from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize("weighted", [False, True])
def test_active_calibration_class_order(monkeypatch, weighted):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from study_selective_prevalence import _match

    gen = torch.Generator().manual_seed(159)
    y = torch.randint(4, (120,), generator=gen)
    count = torch.tensor([30., 80., 280., 400.])
    z = torch.randn(len(y), 4, generator=gen)
    bias = _match(z, y, count, 12., weighted)
    other = _match(z.flip(1), 3 - y, count.flip(0), 12., weighted)
    torch.testing.assert_close(bias, other.flip(0))
    torch.testing.assert_close(bias.sum(), torch.tensor(0.))
    assert bias[0] < bias[3]
    with pytest.raises(ValueError):
        _match(z[:-1], y, count, 1., weighted)


def test_uninformative_active_calibration(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from study_selective_prevalence import _match

    y = torch.arange(3).repeat(100)
    z = torch.zeros(300, 3)
    count = torch.tensor([300, 600, 1200])
    shift = _match(z, y, count, .1, True)
    torch.testing.assert_close(shift.softmax(0), (count + 1.) / (count + 1.).sum(), atol=.001, rtol=.001)
