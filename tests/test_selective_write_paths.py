"""A800: python -m pytest tests/test_selective_write_paths.py."""

import itertools
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_write_paths import _effects, _mixed, _predict, RULES
from tabicl._model._selective import read_context
from tabicl._model.tabicl import TabICL


def _model():
    torch.manual_seed(71)
    return TabICL(
        max_classes=3, embed_dim=16, col_num_blocks=2, col_nhead=2, col_num_inds=8, row_num_blocks=2,
        row_nhead=2, row_num_cls=2, icl_num_blocks=12, icl_nhead=2, zero_init=False,
        icl_ssmax="qassmax-mlp-elementwise",
    ).eval().icl_predictor


def test_exact_marginals():
    rng = np.random.default_rng(311)
    scores = rng.normal(size=(2, 7, 16))
    ref = np.zeros((2, 7, 4))
    for order in itertools.permutations(range(4)):
        mask = 0
        for i in order:
            ref[..., i] += (scores[..., mask | (1 << i)] - scores[..., mask]) / 24.
            mask |= 1 << i
    np.testing.assert_allclose(_effects(scores), ref)


def test_zero_and_nonzero_interventions():
    model = _model()
    h, d = torch.randn(2, 1, 29, 32)

    def pred(x):
        return read_context(model, x[:, :19], x[:, 19:], 3)

    z = torch.zeros_like(d)
    for rule in RULES:
        torch.testing.assert_close(_predict(model, h[:, :19], h[:, 19:], 3, z, rule), pred(h))
    for rule in ("p00", "unpackedoff"):
        torch.testing.assert_close(_predict(model, h[:, :19], h[:, 19:], 3, d, rule), pred(h))
    for rule in ("p15", "unpackedon"):
        torch.testing.assert_close(_predict(model, h[:, :19], h[:, 19:], 3, d, rule), pred(h + d))
    for layer in model.tf_icl.blocks:
        assert not layer.attn._forward_pre_hooks and not layer._forward_pre_hooks


def test_observed_qkv_and_residual():
    first = _model().tf_icl.blocks[0]
    a, b = torch.randn(2, 1, 29, 32)
    for mask in range(16):
        seen = []
        with _mixed(first, a, b, 14, mask, False):
            hook = first.attn.register_forward_pre_hook(lambda _, args: seen.append(args))
            first(b if mask & 1 else a, train_size=14)
            hook.remove()
        assert len(seen) == 1
        for j, x in enumerate(seen[0]):
            target = b if mask & (2 << j) else a
            if first.norm_first:
                target = first.norm1(target)
            torch.testing.assert_close(x, target if j == 0 else target[:, :14])


def test_remove_hooks_when_aborted():
    block = _model().tf_icl.blocks[0]
    a = torch.randn(1, 13, 32)
    with pytest.raises(ValueError):
        with _mixed(block, a, a, 9, 5, False):
            block(a, train_size=7)
    assert not block.attn._forward_pre_hooks
