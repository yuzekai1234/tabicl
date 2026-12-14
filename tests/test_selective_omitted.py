"""A800: python -m pytest tests/test_selective_omitted.py."""

from dataclasses import replace
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_omitted import OmittedIndex, PathExtras, _depth, SLICES
from _selective_sorted_memory import SortedPrior
from tabicl._model._anchor_fold import FoldGeometry, _unmasked
from tabicl._model._anchor_distinct import DistinctIndex


def _sample() -> tuple:
    g = torch.Generator().manual_seed(31)
    x = torch.randint(14, (1160, 9), generator=g).float()
    y = torch.randint(3, (len(x),), generator=g).float()
    x[300:400] = x[10]
    return x[:864], y[:864], x[864:1090], y[864:1090], x[1090:]


def test_all_groups_match_the_original_small_table_search() -> None:
    x, y, a, b, q = _sample()
    fit = FoldGeometry.fit(x, y, 3, 156, "wide", 0, False)
    obj = OmittedIndex.compile(fit)
    raw = DistinctIndex.build(fit.calibration, fit.order, "unique", 156, False, inverted_min_keys=1)
    torch.testing.assert_close(_unmasked(obj.index, None, q), _unmasked(raw, None, q))
    assert obj.diagnostics()["keys"] == len(x.unique(dim=0))
    assert not obj.index.tied.active.any()
    assert obj.diagnostics()["candidate_slots"] >= obj.diagnostics()["keys"]
    assert obj.index.inverted.size == obj.diagnostics()["keys"]
    assert len(obj.tensors()) == len(obj.index.tensors()) + len(obj.base.tensors())
    extras = PathExtras(obj.base)
    assert extras.width + 3 == obj.base.width
    matrix = obj.base.read(q)
    j = obj.base.sorted.width
    torch.testing.assert_close(extras.read(q), torch.cat((matrix[:, :, :j], matrix[:, :, j + 3:]), 2))
    scores = obj.read(q)
    for name, span in SLICES.items():
        alt = replace(obj, mode=name)
        truth = torch.cat((matrix, scores[:, :, obj.base.width:][:, :, span]), dim=2)
        torch.testing.assert_close(alt.read(q), truth)
        assert truth.size(2) == alt.width
    p = SortedPrior.fit(obj, a, b, 156)
    held = p.order.tensor_split(2)[0]
    b[held] = (b[held] + 1) % 3
    after = SortedPrior.fit(obj, a, b, 156)
    torch.testing.assert_close(p.active[held], after.active[held])
    torch.testing.assert_close(p.read(q)[:1], p.read(q[:1]))


@pytest.mark.parametrize("n", [1, 800, 15900, 65536, 163840, 1_230_000, 10**9])
def test_list_depth_grows_beyond_original_cap(n: int) -> None:
    groups = 2 ** _depth(n)
    assert 1 <= groups <= n
    if n >= 65536:
        assert .5 * n**.5 < groups <= n**.5
    if n >= 10**9:
        assert groups > 1024


def test_no_overflow_for_empty_features() -> None:
    with pytest.raises(ValueError):
        _depth(0)
    x, y, *_ = _sample()
    with pytest.raises(ValueError):
        OmittedIndex.compile(FoldGeometry.fit(x, y, 3, 156, "none", 0, False))
