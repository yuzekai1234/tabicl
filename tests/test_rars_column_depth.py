"""On A800: PYTHONPATH=src:.:scripts python -m pytest -q tests/test_rars_column_depth.py."""

import pytest
import torch

from _rars_column_depth import MODES, bill, encode, geometry
from _rars_lab import frozen
from _rars_reg_model import Frozen
from _selective_neural_flops import NeuralSpec
from study_rars_column_depth import CFG
from tabicl._model._tiled_context import tiled_rows


@pytest.mark.parametrize("mode", MODES)
def test_last_column_update_discards_all_omitted_rows(mode: str) -> None:
    length, sizes = geometry(mode, 5, 19, 7, 4)
    assert length == {"native": 5, "repeat": 20}.get(mode, 19)
    assert sizes[-1][1] == 12
    expected = {"first": [19, 5, 5, 5], "last": [5, 5, 5, 19]}.get(mode, [length]*4)
    assert [m for m, _ in sizes] == expected
    assert all(q == 12 for _, q in sizes) if mode == "first" else sizes[0][1] == length+7


@pytest.mark.parametrize("config", (("other", 4, 16, 2, 3), ("first", 4, 17, 2, 3),
                                    ("all", 5, 17, 2, 1), ("native", 5, 17, 0, 3)))
def test_invalid_protocol(config: tuple) -> None:
    with pytest.raises(ValueError):
        geometry(*config)


@pytest.fixture(scope="module", params=("class", "regression"))
def task(request: pytest.FixtureRequest) -> tuple:
    if request.param == "class":
        return frozen()[0], CFG, "first"
    engine = Frozen()
    return engine.model, engine.cfg, engine.precision


@torch.no_grad()
@pytest.mark.parametrize("mode", MODES)
def test_shapes_and_query_isolation(task: tuple, mode: str) -> None:
    model, cfg, precision = task
    torch.manual_seed(9041)
    k, n, q, d = 13, 51, 7, 14
    x = torch.randn(n+q, d, device="cuda")
    y = torch.arange(n, device="cuda").float() % 4 if model.max_classes else torch.randn(n, device="cuda")
    spec = NeuralSpec.read(model)
    a = encode(model, cfg, x, y, k, mode, precision, cell_limit=128)
    b = encode(model, cfg, torch.cat((x[:-1], -x[-1:])), y, k, mode, precision, cell_limit=128)
    assert torch.equal(a.hidden[:, :-1], b.hidden[:, :-1])
    assert torch.equal(a.active, b.active)
    assert a.hidden.size(1) == k+q and a.active.size(1) == k
    raw = spec.count(k, q, d, cell_limit=128)
    assert a.bill == bill(spec, mode, k, n, q, d, cell_limit=128)
    for name, cost in raw.items():
        if not name.startswith("col_") or mode == "native":
            assert a.bill[name] == cost
    if mode in ("native", "repeat"):
        c = encode(model, cfg, x, torch.cat((y[:k], y[k:].roll(1))), k, mode, precision, cell_limit=128)
        assert torch.equal(a.hidden, c.hidden)
    if mode == "native":
        original = tiled_rows(model, torch.cat((x[:k], x[n:]))[None], y[:k][None], cfg, precision, cell_limit=128)
        assert torch.equal(a.hidden, original)
    if mode == "all":
        full = tiled_rows(model, x[None], y[None], cfg, precision, cell_limit=128)
        short = torch.cat((full[:, :k], full[:, n:]), 1)
        torch.testing.assert_close(a.hidden.float(), short.float(), atol=.01 if model.max_classes else .0001, rtol=.01)
