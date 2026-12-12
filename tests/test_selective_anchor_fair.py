"""Ensure the enhanced teacher and the zero-deep control cannot hide work."""

from pathlib import Path

import pytest
import torch


def _module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import study_selective_fair as fair

    return fair


def _trace(k, q, depth=2):
    return dict(calls=[1] * depth, support=[k] * depth, query=[q] * depth, summary=[0] * depth,
                pairs=[k * k] * depth, query_pairs=[k * q] * depth)


def test_teacher_charges_both_distinct_support_contexts(monkeypatch):
    fair = _module(monkeypatch)
    dense, cal = _trace(100, 16), _trace(80, 20)
    record = dict(n=100, q=16, k=180, role="full", probes=20, selection=25, profile="1/4")
    counts = fair._verify(record | fair._cost(dense, cal, depth=2))
    assert counts["fraction"] == 1.8 and counts["calls"] == 4
    assert counts["calibration_updates"] == 40 and counts["updates"] == 360
    assert counts["total_pairs"] == pytest.approx(1 + 8000 / 11600)
    with pytest.raises(ValueError, match="Unaccounted"):
        fair._verify(record | dense)
    only = fair._verify(record | dict(k=0, role="shallow") | fair._cost(depth=2))
    assert only["calls"] == only["state_ratio"] == only["total_pairs"] == 0


def test_shallow_control_does_not_read_deep_logits(monkeypatch):
    fair = _module(monkeypatch)
    torch.manual_seed(32)
    pair = ({"pool1": torch.randn(48, 3)}, {"pool1": torch.randn(32, 3)})
    prior = (torch.ones(48, 3), torch.ones(32, 3))
    y = torch.randint(0, 3, (48,))
    first = fair._read(pair, y, fair.POOL, 24., prior)
    pair[0]["deep"] = prior[0] * torch.nan
    pair[1]["deep"] = prior[1] * torch.nan
    torch.testing.assert_close(first, fair._read(pair, y, fair.POOL, 24., prior))
    with pytest.raises(ValueError, match="Delta"):
        fair._read(pair, y, fair.MIX, 24., prior)

def test_matched_attribution_tracks_same_ids_and_raw_outputs(monkeypatch):
    from argparse import Namespace

    from tabicl._model.inference_config import InferenceConfig
    from tabicl._model.tabicl import TabICL

    fair = _module(monkeypatch)
    import study_selective_attribution as attr

    torch.manual_seed(62)
    model = TabICL(max_classes=3, embed_dim=16, col_num_blocks=1, col_nhead=2, col_num_inds=8, row_num_blocks=1,
                   row_nhead=2, row_num_cls=2, icl_num_blocks=2, icl_nhead=2, zero_init=False).eval()
    config = InferenceConfig()
    config.update_from_dict({name: dict(device=torch.device("cpu"), use_amp=False, use_fa3=False, offload=False)
                             for name in ("COL_CONFIG", "ROW_CONFIG", "ICL_CONFIG")})
    clf = Namespace(model_=model, inference_config_=config, n_classes_=3, softmax_temperature=.9)
    args = Namespace(encoder="fp32", adapt=3, representation="hybrid", penalty=24.)
    x, y = torch.randn(428, 9), torch.randint(3, (400,)).float()
    x[:150] = x[150:300]
    ids, probes = attr._plan(x[:400], y, 3, 100, 42, 48, "floor")
    ledger = attr.anchor.DeepLedger(model.icl_predictor)
    teacher, full = ledger.measure(lambda: attr.setup._predict(clf, x, y, "fp32"))
    outputs = {}
    for tag, result, costs in attr._methods(args, clf, x, y, 42, ids, probes, ledger, teacher, full):
        assert tag not in outputs and result.shape == (28, 3) and torch.isfinite(result).all()
        role = "full" if tag.startswith("full") else "shallow" if tag.startswith("shallow") else "anchor"
        record = dict(n=400, q=28, k=costs["support"][0], probes=48, role=role, profile="1/4", selection=100)
        fair._verify(record | costs)
        outputs[tag] = result
    assert set(outputs) == set(attr.MODES)
    torch.testing.assert_close(outputs["shallowprior"][0].expand(28, 3), outputs["shallowprior"])
    assert not torch.equal(outputs["input"], outputs["subset"])
    assert not torch.equal(outputs["both"], outputs["shuffleboth"])

def test_true_permutation_and_inverse_decoding(monkeypatch):
    import numpy as np

    _module(monkeypatch)
    from study_selective_permutation import _permute

    x = torch.arange(44).view(11, 4)
    y = torch.tensor([0., 1., 2., 0., 1., 2.])
    order = np.array([2, 0, 1])
    data, labels, index = _permute(x, y, order, 37, 403)
    assert not torch.equal(x, data) and not torch.equal(y, labels)
    assert torch.equal(x.sort(1).values, data.sort(1).values)
    raw = torch.nn.functional.one_hot(y.long(), 3)
    new = torch.nn.functional.one_hot(labels.long(), 3)
    torch.testing.assert_close(raw[:, order], new[:, index])
    torch.testing.assert_close(_permute(x[:6], y, order, 37, 403)[0], data[:6])
