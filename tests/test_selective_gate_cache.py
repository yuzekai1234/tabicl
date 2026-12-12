"""The posterior training cache re-encodes K+Q and keeps native class IDs."""

from pathlib import Path

import pytest
import torch

from tabicl._model.inference_config import InferenceConfig
from tabicl._model.tabicl import TabICL


@pytest.mark.parametrize("divisor", [2, 4, 8])
def test_gate_task_cache_native_targets(monkeypatch, divisor):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from cache_selective_gate import _task

    torch.manual_seed(15)
    model = TabICL(max_classes=10, embed_dim=16, col_num_blocks=2, col_nhead=2, col_num_inds=8,
                   row_num_blocks=2, row_nhead=2, row_num_cls=2, icl_num_blocks=2, icl_nhead=2).eval()
    cfg = InferenceConfig()
    cfg.ROW_CONFIG.use_amp = False
    x = torch.randn(683, 11)
    y = 2 + 3 * torch.randint(3, (640,))
    data = _task(model, cfg, x, y, divisor, 74, "none")
    k = len(y) // divisor
    assert data["inputs"].shape == (k + 43, 32)
    assert data["active"].shape == (k,) and data["size"].item() == 3
    torch.testing.assert_close(data["active"], y[data["ids"]])
    torch.testing.assert_close(data["local"] * 3 + 2, data["active"])
    assert data["counts"].sum() == len(y) and not data["scores"][:, 3:].any()
    assert not data["write"][3:].any() and not data["predicted"][:, 3:].any()
    subset = _task(model, cfg, torch.cat((x[:640], x[[657, 644]])), y, divisor, 74, "none")
    torch.testing.assert_close(data["ids"], subset["ids"])
    torch.testing.assert_close(data["scores"][k:][[17, 4]], subset["scores"][k:])
    torch.testing.assert_close(data["inputs"][k:][[17, 4]], subset["inputs"][k:], rtol=2e-3, atol=2e-4)
