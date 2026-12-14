"""Exactness controls and tests for fixed-size native column and row tiles."""

import numpy as np
import pytest
import torch

from tabicl import TabICLClassifier
from tabicl._model._partition_batch import _batch
from tabicl._model._tiled_context import PRECISIONS, tiled_logits, tiled_rows
from tabicl._model.inference_config import InferenceConfig
from tabicl._model.tabicl import TabICL
from tabicl.selective import PartitionClassifier


def _toy(device, grouping="same", amp=False):
    torch.manual_seed(369)
    params = dict(
        max_classes=3, embed_dim=16, col_num_blocks=2, col_nhead=2, col_num_inds=8, row_num_blocks=2,
        row_nhead=2, row_num_cls=2, icl_num_blocks=2, icl_nhead=2, col_feature_group=grouping,
    )
    model = TabICL(**params).to(device).eval()
    config = InferenceConfig()
    config.update_from_dict({name: dict(device=torch.device(device), use_amp=amp, use_fa3=False, offload=False)
                             for name in ("COL_CONFIG", "ROW_CONFIG", "ICL_CONFIG")})
    x = torch.randn(3, 53, 8, device=device)
    y = torch.randint(3, (3, 44), device=device).float()
    return model, config, x, y, params


@pytest.mark.parametrize("grouping", [False, "same", "valid"])
@pytest.mark.parametrize("limit", [150, 320, 65536])
def test_tiled_fp32_matches_official_projection(grouping, limit):
    model, config, x, y, _ = _toy("cpu", grouping)
    out = tiled_logits(model, x, y, config, 3, cell_limit=limit)
    standard = _batch(model, x, y, config, 3)
    torch.testing.assert_close(out, standard, atol=2e-5, rtol=2e-5)
    x[:, -1] = -999.
    changed = tiled_logits(model, x, y, config, 3, cell_limit=limit)
    torch.testing.assert_close(changed[:, :-1], out[:, :-1], atol=2e-5, rtol=2e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Mixed precision audit uses CUDA AMP")
@pytest.mark.parametrize("precision", PRECISIONS)
def test_cuda_precision_variants_are_finite_and_independent(precision):
    model, config, x, y, _ = _toy("cuda", amp=True)
    a = tiled_logits(model, x, y, config, 3, precision, cell_limit=350)
    x[:, -2] = 7.
    b = tiled_logits(model, x, y, config, 3, precision, cell_limit=350)
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    torch.testing.assert_close(a[:, :-2], b[:, :-2], atol=.0001, rtol=.0001)


@pytest.mark.parametrize("budget", [13, 69])
def test_classifier_supports_same_fast_path_for_unpartitioned_baseline(tmp_path, budget):
    model, _, x, _, params = _toy("cpu")
    file = tmp_path / "toy.ckpt"
    torch.save(dict(config=params, state_dict=model.state_dict()), file)
    x = x[0].numpy()
    y = np.arange(44) % 3
    common = dict(model_path=file, device="cpu", use_amp=False)
    if budget == 69:
        ref = TabICLClassifier(n_estimators=1, allow_auto_download=False, **common)
    else:
        ref = PartitionClassifier(active_rows=budget, routing="top2", **common)
    old = ref.fit(x[:44], y).predict_proba(x[44:])
    trial = PartitionClassifier(active_rows=budget, routing="top2", context_batch_size=4, encoder="inherit", **common)
    trial.fit(x[:44], y)
    assert trial.cache_bytes_ > 0
    assert trial.support_slots_ == (52 if budget == 13 else 44)
    np.testing.assert_allclose(old, trial.predict_proba(x[44:]), atol=2e-5)
    with pytest.raises(ValueError, match="cache"):
        trial.set_params(cache=True).fit(x[:44], y)


def test_tiled_rows_reject_unknown_precision_or_training():
    model, config, x, y, _ = _toy("cpu")
    with pytest.raises(ValueError):
        tiled_rows(model, x, y, config, "unsupported")
    with pytest.raises(ValueError):
        tiled_rows(model.train(), x, y, config)

@pytest.mark.parametrize("grouping", [False, "same", "valid"])
def test_added_groups_do_not_change_raw_membership(grouping):
    model, config, x, y, _ = _toy("cpu", grouping)
    original = model.col_embedder.feature_grouping(x)
    extra = torch.randn(*x.shape[:2], 2, original.size(3))
    seen = []
    handle = model.col_embedder.in_linear.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    try:
        logits = tiled_logits(model, x, y, config, 3, cell_limit=350, extra_groups=extra)
    finally:
        handle.remove()
    groups = torch.cat(seen, 1).transpose(1, 2)
    torch.testing.assert_close(groups, torch.cat((original, extra), 2))
    extra[:, -1] = -91.
    changed = tiled_logits(model, x, y, config, 3, cell_limit=350, extra_groups=extra)
    torch.testing.assert_close(changed[:, :-1], logits[:, :-1])
    with pytest.raises(ValueError, match="feature groups"):
        tiled_logits(model, x, y, config, 3, extra_groups=extra[:, :-1])

@pytest.mark.parametrize("precision", ["fp32", "amp", "first"])
def test_cached_inducing_summary_matches_recompute_across_tiles(precision):
    device = "cpu" if precision == "fp32" else "cuda"
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("AMP requires CUDA")
    model, config, x, y, _ = _toy(device, amp=device == "cuda")
    width = model.col_embedder.feature_grouping(x).size(-1)
    extra = torch.randn(*x.shape[:2], 3, width, device=x.device)
    expected = tiled_rows(model, x, y, config, precision, 360, extra)
    summaries = []
    prefix = tiled_rows(model, x[:, :47], y, config, precision, 315, extra[:, :47], summaries)
    assert len(summaries) == 2
    query = tiled_rows(model, x[:, 47:], y[:, :0], config, precision, 55, extra[:, 47:], summaries)
    tol = .01 if device == "cuda" else 2e-5
    torch.testing.assert_close(torch.cat((prefix, query), dim=1), expected, atol=tol, rtol=tol)
    with pytest.raises(ValueError, match="cached"):
        tiled_rows(model, x[:, 47:], y[:, :0], config, precision, column_cache=summaries)
    with pytest.raises(ValueError):
        tiled_rows(model, x, y, config, precision, column_cache=summaries)
