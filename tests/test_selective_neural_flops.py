"""A800: python -m pytest tests/test_selective_neural_flops.py."""

from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from study_selective_bound import _bounded
from _selective_neural_flops import AttentionSpec, NAMES, NeuralSpec, ShapeTrace
from tabicl._model._tiled_context import tiled_logits
from tabicl._model.tabicl import TabICL


# ---- Deliberately asymmetric lengths and tiny tiles with short final tiles
@pytest.mark.parametrize("bounded", [True, False])
@pytest.mark.parametrize("group,scale,added", [
    ("same", "qassmax-mlp-elementwise", 0), ("valid", "ssmax-mlp", 1), (False, "none", 0),
])
def test_shape_accounting_matches_pytorch(group, scale, added: int, bounded: bool):
    model = TabICL(embed_dim=16, col_num_blocks=2, col_nhead=2, col_num_inds=5, col_ssmax=scale,
                   row_num_blocks=3, row_nhead=2, row_num_cls=2, icl_nhead=4, icl_num_blocks=2,
                   col_feature_group=group, icl_ssmax=scale, ff_factor=3).eval()
    flags = SimpleNamespace(use_amp=False)
    cfg = SimpleNamespace(ROW_CONFIG=flags, COL_CONFIG=flags, ICL_CONFIG=flags)
    x, y = torch.randn(1, 18, 7), torch.randint(0, 3, (1, 11))
    extra = torch.randn(1, 18, added, 3) if added else None
    spec = NeuralSpec.read(model)
    cost = spec.count(11, 7, 7, added, 37)
    assert set(cost) == set(NAMES)
    assert cost["icl_qk"] == cost["icl_av"] == 2 * 2 * 18 * 11 * 32
    assert cost["decoder"] == 2 * 18 * (32 * 64 + 64 * 10)
    g = spec.groups(7, added)
    r = g + 2
    assert cost["row_qk"] == 2 * 18 * (2 * r * r + 2 * r) * 16
    assert cost["col_qk"] == 2 * 2 * 16 * g * 5 * (11 + 18)
    with _bounded() if bounded else nullcontext(), ShapeTrace(model).capture() as trace:
        out = tiled_logits(model, x, y, cfg, 3, "fp32", cell_limit=37, extra_groups=extra)
    trace.verify(cost)
    assert out.shape == (1, 7, 3)
    altered = dict(cost, col_out=1)
    with pytest.raises(ValueError, match="col_out"):
        trace.verify(altered)
    with pytest.raises(ValueError):
        spec.count(0, 2, 4)


def test_separate_query_and_key_projections():
    a = AttentionSpec(32, 4, 128, 90, 17)
    cost = a.costs(5, 3, 11, 2)
    assert cost["q"] == cost["out"] == 2 * 5 * 3 * 32 ** 2
    assert cost["kv"] == 4 * 5 * 11 * 32 ** 2
    assert cost["scale"] == 90 * 5 * 3 + 2 * 17
    with pytest.raises(ValueError):
        a.costs(1, 4, 5, 2)
