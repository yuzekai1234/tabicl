"""A class-wise residual must be exchangeable, bounded and query independent."""

import importlib
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from tabicl._model._regional_mixer import RegionalMixer


def _inputs():
    torch.manual_seed(75)
    logits = torch.randn(2, 9, 4, 6)
    mass = torch.randn(2, 9, 4).softmax(-1)
    counts = torch.randint(1, 10, (2, 4, 6)).float()
    counts[..., -1] = 0
    prior = F.normalize(counts.sum(1), p=1., dim=1)
    return logits, mass, counts, prior


def test_zero_init_and_gradient():
    x, w, counts, prior = _inputs()
    layer = RegionalMixer(16)
    result = layer(x, w, counts, prior)
    torch.testing.assert_close(result, (x * w[..., None]).sum(2), atol=0, rtol=0)
    result.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters())
    assert layer.final[-1].weight.grad.abs().sum() > 0


def test_permutation_missing_labels_and_independence():
    x, w, counts, prior = _inputs()
    layer = RegionalMixer(21)
    torch.nn.init.normal_(layer.final[-1].weight)
    result = layer(x, w, counts, prior)
    other = layer(x[:, :2].flip((2, 3)), w[:, :2].flip(2), counts.flip((1, 2)), prior.flip(1))
    torch.testing.assert_close(result[:, :2], other.flip(-1), atol=3e-6, rtol=1e-5)
    base = (x * w[..., None]).sum(2)
    assert (result - base).abs().max() < 1.801
    torch.testing.assert_close(result[..., -1], base[..., -1])
    reduced = layer(x[..., :-1], w, counts[..., :-1], prior[..., :-1])
    torch.testing.assert_close(result[..., :-1], reduced, atol=3e-6, rtol=1e-5)
    with pytest.raises(ValueError):
        layer(x, w[..., :2], counts, prior)


def test_identical_contexts_and_prior():
    x, w, counts, _ = _inputs()
    layer = RegionalMixer(13)
    torch.nn.init.normal_(layer.final[-1].weight)
    counts = counts[:, :1].expand_as(counts)
    prior = F.normalize(counts[:, 0], p=1., dim=1)
    logits = x[:, :, :1].expand_as(x)
    merged = layer(logits, w, counts, prior)
    torch.testing.assert_close(merged, x[:, :, 0], atol=2e-6, rtol=1e-5)


def test_student_does_not_use_cached_target_or_rows(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    train = importlib.import_module("train_selective")
    model = train.TabICL(
        max_classes=4, embed_dim=16, col_num_blocks=2, col_nhead=2, col_num_inds=8,
        row_num_blocks=2, row_nhead=2, row_num_cls=2, icl_num_blocks=2, icl_nhead=2, dropout=0.,
    ).requires_grad_(False).train()
    head = train.Student(model.icl_predictor, "reader_mixer", RegionalMixer(16), model)
    labels, features = torch.randint(3, (2, 95)), torch.randn(2, 108, 6)
    cap, rows = torch.zeros(2, 32, dtype=torch.long), torch.randn(2, 108, 32)
    actual = head(rows, labels, cap, 173, features)
    torch.testing.assert_close(actual, head(rows * 80, labels, cap, 173, features))
    assert actual.shape == (2, 13, 4)
    actual.square().mean().backward()
    assert head.reader.final[-1].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.parameters())
