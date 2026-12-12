"""The column groups may depend on K but must have no query-to-query coupling."""

from pathlib import Path

import pytest
import torch

from tabicl._model._anchor_calibration import Calibration


@pytest.mark.parametrize("classes", [2, 5])
@pytest.mark.parametrize("width", [1, 3])
def test_grouped_inputs_ignore_other_queries(monkeypatch, classes, width):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from study_selective_grouped import GROUPS, _groups

    gen = torch.Generator().manual_seed(71)
    names = ("deep", "pool4", "pool16", "pair8", "pair32", "exact1", "exact16", "tree4", "tree12", "tree32")
    k = 150
    c = 1 if classes == 2 else classes
    terms = {name: torch.randn(200, classes, generator=gen) for name in names}
    source = torch.randn(1, 200, c, width, generator=gen)
    reader = Calibration(names, torch.randn(len(names), generator=gen))
    blocks = dict(_groups(reader, terms, k, width, source))
    shorter = {key: value[:170] for key, value in terms.items()}
    checks = dict(_groups(reader, shorter, k, width, source[:, :170]))
    assert tuple(blocks) == GROUPS and blocks["bare"] is None
    for tag in GROUPS[1:]:
        assert blocks[tag].shape in ((1, 200, c, width), (1, 200, c * 2, width))
        assert torch.isfinite(blocks[tag]).all()
        torch.testing.assert_close(blocks[tag][:, :170], checks[tag], atol=1e-5, rtol=1e-5)
