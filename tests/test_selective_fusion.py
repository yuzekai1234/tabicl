"""Functional and statistical checks for the supervised evidence readout."""

import pytest
import torch

from tabicl._model._evidence import Votes
from tabicl._model._fusion import EvidenceFusion, angular_evidence
from tabicl._model.learning import ICLearning


def _case() -> tuple:
    torch.manual_seed(947)
    x = torch.randn(2, 172, 9)
    y = torch.stack([torch.arange(153) % 4, torch.arange(153) % 2])
    ids = torch.stack([torch.randperm(153)[:37] for _ in range(2)])
    logits = torch.randn(2, 19, 5)
    return x, y, ids, logits


def test_evidence_padded_vocab_and_matched_read():
    x, y, ids, logits = _case()
    a, b = angular_evidence(x, y, ids, logits.size(-1))
    for i, c in enumerate((4, 2)):
        ref = Votes.read(x[i], y[i], ids[i], c)
        torch.testing.assert_close(a[i, :, :, :c], ref.complete)
        torch.testing.assert_close(b[i, :, :, :c], ref.active)
        assert not a[i, :, :, c:].any()
    torch.testing.assert_close(a.sum(-1), torch.ones_like(a[..., 0]))


@pytest.mark.parametrize("only", ["both", "pool", "delta"])
def test_fusion_identity_symmetry_and_independence(only):
    x, y, ids, logits = _case()
    c, k = logits.size(-1), ids.size(1)
    a, b = angular_evidence(x, y, ids, c)
    reader = EvidenceFusion()
    torch.testing.assert_close(reader.combine(logits, a, b, y, k, only=only), logits)
    torch.nn.init.normal_(reader.decide[-1].weight, std=0.3)
    out = reader.combine(logits, a, b, y, k, only=only)
    assert not torch.allclose(logits, out)
    torch.testing.assert_close(out[1, :, 2:], logits[1, :, 2:])
    torch.testing.assert_close(reader.combine(logits, a, b, y, len(y[0])), logits)
    perm = torch.tensor([1, 0, 3, 2, 4])
    flip = reader.combine(logits[..., perm], a[..., perm], b[..., perm], perm[y], k, only=only)
    torch.testing.assert_close(out[..., perm], flip)
    one = reader.combine(logits[:, :1], a[:, :1], b[:, :1], y, k, only=only)
    torch.testing.assert_close(one, out[:, :1])
    with pytest.raises(ValueError):
        reader.combine(logits, a, b, y, 0)


def test_only_readout_is_trained():
    x, y, ids, _ = _case()
    predictor = ICLearning(
        max_classes=5, out_dim=5, d_model=16, num_blocks=2, nhead=2,
        dim_feedforward=32, zero_init=False, ssmax=True,
    ).eval()
    hidden = torch.randn(2, 37 + 19, 16)
    reader = EvidenceFusion()
    output = reader(predictor, hidden, x, y, ids)
    output.square().mean().backward()
    assert all(p.grad is None for p in predictor.parameters())
    assert all(p.grad is not None and p.grad.isfinite().all() for p in reader.parameters())
    assert reader.decide[-1].weight.grad.norm() > 0
