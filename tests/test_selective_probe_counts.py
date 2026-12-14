"""Verify support-only gated partition statistics against the reference counts."""

from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from tabicl._model._axis_regions import _probe_counts, column_scale_gain
from tabicl._model._rank_memory import _bounds, _local_counts


# ---- Probe distributions
@pytest.mark.parametrize("n,d,c", [(128, 1, 2), (500, 8, 5), (2048, 35, 10), (127, 3, 2)])
def test_gain_unchanged_at_all_scales(monkeypatch, n, d, c):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from validate_selective_columns import _original

    rng = torch.Generator().manual_seed(1)
    x = torch.randn(n, d, generator=rng)
    x[:, ::3] = x[:, ::3].round()
    y = torch.randint(0, c, (n,), generator=rng)
    if c == 2:
        y = y.bool()
    torch.testing.assert_close(column_scale_gain(x, y, c, 17), _original(x, y, c, 17))


@pytest.mark.parametrize("n,d,c", [(7, 3, 3), (333, 7, 2)])
def test_prefix_matches_all_classes_with_tied_windows(n, d, c):
    rng = torch.Generator().manual_seed(26)
    x = torch.randint(0, 4, (n, d), generator=rng).float()
    x[:, 0] = 1
    probes = torch.randint(-1, 6, (51, d), generator=rng).float()
    ordered, order = x.T.contiguous().sort()
    labels = torch.randint(0, c, (n,), generator=rng)
    targets = torch.randint(0, c, (len(probes),), generator=rng)
    widths = torch.tensor([1, 2, 3, 17, 64, n, n + 5])
    observed, sizes = _probe_counts(ordered, order, labels, targets, probes, widths, c)
    prefix = F.pad(F.one_hot(labels[order], c).float().cumsum(1), (0, 0, 1, 0))
    left, right = _bounds(ordered, probes)
    for i, width in enumerate(widths.tolist()):
        count, size = _local_counts(ordered, prefix, left, right, width)
        expected = count.gather(2, targets[None, :, None].expand(d, -1, 1)).squeeze(-1)
        assert torch.equal(observed[i], expected)
        assert torch.equal(sizes[i], size)
