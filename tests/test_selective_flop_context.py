"""A800: python -m pytest tests/test_selective_flop_context.py."""

from pathlib import Path
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import _selective_flop_context as work
from tabicl._model.tabicl import TabICL


# ---- Synthetic tensors and a tiny network, still 12 neural blocks
def _fixture() -> SimpleNamespace:
    rng = torch.Generator().manual_seed(51523)
    x = torch.randn(460, 6, generator=rng)
    y = torch.randint(3, (460,), generator=rng).float()
    query = torch.randn(13, 6, generator=rng)
    model = TabICL(embed_dim=16, col_num_blocks=1, col_nhead=2, col_num_inds=5, col_ssmax="ssmax-mlp",
                   row_num_blocks=2, row_nhead=2, row_num_cls=2, icl_nhead=4, icl_num_blocks=12).eval()
    flags = SimpleNamespace(use_amp=False)
    cfg = SimpleNamespace(ROW_CONFIG=flags, COL_CONFIG=flags, ICL_CONFIG=flags)
    return SimpleNamespace(x=x, y=y, query=query, model=model, config=cfg, spec=work.NeuralSpec.read(model),
                           c=3, clf=SimpleNamespace(softmax_temperature=.9),
                           metrics=lambda z: dict(score=z.float().mean().item()))


def test_budgets_and_ledger_ownership():
    obj = _fixture()
    dense, receipt = work.full(obj)
    rows = list(work.draw(obj, dense, 115, 11, ["base", "union"], ["resolution", "variance"]))
    assert len(rows) == 15
    values = {r["arm"]: r for r in rows}
    assert len(values) == 15
    for name, row in values.items():
        expected = receipt if name.endswith("_full") else values["subset"]
        assert row["neural"] == expected["neural"]
        assert row["trace"] == expected["trace"]
        assert row["assigned"] == expected["assigned"] or name == "stratified"
        assert row["trace"]["query"] == [13] * 12
    for kind in ("base", "union"):
        prior = values[kind + "_late"]["reader"]["total"]
        fit = values[kind + "_full"]["reader"]["total"]
        measured = values[kind + "_variance"]["reader"]
        assert prior["matmul"] == fit["matmul"] < measured["total"]["matmul"]
        assert "write" not in values[kind + "_late"]["reader"]["stages"]
        assert measured["stages"]["project"]["matmul"] == 4 * 13 * 32 * 3
    assert not receipt["reader"]["total"]
    assert sum(dense.cost.values()) > sum(values["subset"]["neural"].values())
