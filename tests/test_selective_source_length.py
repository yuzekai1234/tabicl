"""A800: python -m pytest tests/test_selective_source_length.py."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from study_selective_source_length import _lengths, _scale
from tabicl._model._selective import read_context
from tabicl._model.tabicl import TabICL


def test_length_schedules():
    args = (40960, 8192, 12)
    assert _lengths(*args, "actual") == (8192,) * 12
    assert _lengths(*args, "original") == (40960,) * 12
    assert _lengths(*args, "middle") == (8192,) * 4 + (40960,) * 4 + (8192,) * 4
    assert _lengths(*args, "taper") == _lengths(*args, "reverse")[::-1]
    with pytest.raises(ValueError):
        _lengths(30, 60, 4, "actual")


@pytest.mark.parametrize("scaling", ["ssmax", "ssmax-mlp", "qassmax-mlp-elementwise"])
def test_restore_after_counterfactual(scaling):
    torch.manual_seed(100)
    model = TabICL(
        max_classes=3, embed_dim=16, col_num_blocks=2, col_nhead=2, col_num_inds=8, row_num_blocks=2,
        row_nhead=2, row_num_cls=2, icl_num_blocks=3, icl_nhead=2,
        zero_init=False, col_ssmax=scaling, icl_ssmax=scaling,
    ).eval().icl_predictor
    keys = torch.randn(1, 24, 32)
    query = torch.randn(1, 13, 32)
    ref = read_context(model, keys, query, 3)
    with _scale(model, 120, 24, "actual"):
        torch.testing.assert_close(read_context(model, keys, query, 3), ref)
    with _scale(model, 120, 24, "original"):
        assert (read_context(model, keys, query, 3) - ref).abs().max() > 1e-6
    with pytest.raises(ValueError):
        with _scale(model, 120, 25, "shorter"):
            read_context(model, keys, query, 3)
    torch.testing.assert_close(read_context(model, keys, query, 3), ref)
