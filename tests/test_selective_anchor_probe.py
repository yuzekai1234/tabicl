"""Self exclusion and residual values in probe-error retrieval."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from tabicl._model._anchor_probe import ProbeMemory


@pytest.mark.parametrize("unit", [True, False])
@pytest.mark.parametrize("mismatch", [True, False])
def test_query_has_no_access_to_its_own_label(unit, mismatch):
    torch.manual_seed(501)
    keys, scores = torch.randn(80, 9), torch.randn(80, 4)
    y = torch.arange(80) % 4
    keys[1:10] = keys[0]
    a = ProbeMemory.build(keys, scores, y, unit)
    before = a.terms("probe", mismatch=mismatch)
    y[7] = 2
    b = ProbeMemory.build(keys, scores, y, unit)
    after = b.terms("probe", mismatch=mismatch)
    for tag in before:
        torch.testing.assert_close(before[tag][7], after[tag][7])
    assert not torch.allclose(before["probevote256"], after["probevote256"])
    assert torch.isfinite(after["proberes256"]).all()


def test_log_ratios_and_query_independence():
    torch.manual_seed(67)
    keys, scores, y = torch.randn(57, 4), torch.randn(57, 3), torch.arange(57) % 3
    query = torch.randn(18, 4)
    bank = ProbeMemory.build(keys, scores, y, False)
    predicted = bank.terms("test", query)
    neighbors = (query[:, None] - keys[None]).square().sum(2).topk(16, largest=False).indices
    actual = F.one_hot(y[neighbors], 3).sum(1)
    expected = scores.softmax(1)[neighbors].sum(1)
    ratio = torch.log(actual + 1 / 3) - torch.log(expected + 1 / 3)
    torch.testing.assert_close(ratio - ratio.mean(1, keepdim=True), predicted["testres16"])
    single = bank.terms("test", query[:1])
    for tag, value in predicted.items():
        torch.testing.assert_close(value[:1], single[tag])
    with pytest.raises(ValueError):
        bank.terms("test", query, (8, 4))


def test_observed_layers_on_actual_keyword_query(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from study_selective_anchor import DeepLedger
    from study_selective_probe import _forward
    from tabicl._model._anchor_groups import RankGroups
    from tabicl._model.inference_config import InferenceConfig
    from tabicl._model.tabicl import TabICL

    model = TabICL(max_classes=3, embed_dim=16, col_num_blocks=2, col_nhead=2, col_num_inds=8,
                   row_num_blocks=1, row_nhead=2, row_num_cls=2, icl_num_blocks=12, icl_nhead=2).eval()
    config = InferenceConfig()
    config.update_from_dict({name: dict(device=torch.device("cpu"), use_amp=False, use_fa3=False)
                             for name in ("COL_CONFIG", "ROW_CONFIG", "ICL_CONFIG")})
    clf = SimpleNamespace(model_=model, n_classes_=3, inference_config_=config, softmax_temperature=.9)
    x = torch.randn(79, 5)
    y = torch.arange(72) % 3
    ids, probes = torch.arange(16), torch.arange(16, 26)
    rows = torch.cat((x[:26], x[72:]))
    view = SimpleNamespace(clf=clf, y=y, precision="fp32")
    source = RankGroups.fit(x[:72], y, 3, ids, probes, 17)
    ledger = DeepLedger(model.icl_predictor)
    predictions, costs, features = _forward(view, ids, probes, rows, source, ledger)
    assert costs["query"] == [17] * 12 and costs["support"] == [16] * 12
    assert predictions.shape == (17, 3) and set(features) == {"start", "early", "mid", "late"}
    assert all(v.shape[0] == 17 for v in features.values())
