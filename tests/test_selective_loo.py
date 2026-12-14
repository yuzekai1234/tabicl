"""Controls target only one receiver or one set of support labels at a time."""

from pathlib import Path

import pytest
import torch


def test_permutation_is_conditional(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from study_selective_loo import _permutation

    y = (torch.arange(513) % 5).float()
    ids = torch.arange(1, 513, 4)
    altered = _permutation(y, ids, 17)
    assert torch.equal(altered[ids], y[ids])
    assert torch.equal(altered.sort().values, y.sort().values)
    assert not torch.equal(y, altered)
    assert torch.equal(altered, _permutation(y, ids, 17))


@pytest.mark.parametrize("mode", ["support", "query", "mismatch", "both"])
def test_write_receivers(monkeypatch, mode):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from study_selective_loo import _placement

    x = torch.arange(201 * 4).view(1, 201, 4)
    result = _placement(x, 124, mode, 17)
    if mode == "mismatch":
        assert torch.equal(result[:, :124].sort(1).values, x[:, :124])
        assert not torch.equal(result, x)
    else:
        assert torch.equal(result[:, :124], x[:, :124] * (mode != "query"))
    assert torch.equal(result[:, 124:], x[:, 124:] * (mode != "support"))
    assert torch.equal(result[:, :180], _placement(x[:, :180], 124, mode, 17))
    assert result.data_ptr() != x.data_ptr()
