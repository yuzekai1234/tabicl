"""Check the synthetic adapter's initialization, scope and symmetries."""

from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from tabicl._model._anchor_posterior import Pullback
from tabicl._model.tabicl import TabICL


def _task(seed: int = 138) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(123, 32, generator=g)
    z = torch.randn(123, 3, generator=g)
    labels = torch.randint(3, (81,), generator=g)
    counts = torch.bincount(labels, minlength=3) + torch.tensor([150, 5, 50])
    return h, z, labels, counts


def test_posterior_gate_starts_at_analytic_write_and_learns(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _selective_posterior_gate import Evidence, PosteriorGate

    gate = PosteriorGate()
    h, z, y, count = _task()
    k = len(y)
    data = Evidence.from_table(h, z, y, count)
    ref = Pullback.fit(h[:k], z[:k])
    torch.testing.assert_close(gate(data)[0], .5 * ref.message(h, z))
    gate(data).square().mean().backward()
    assert gate.layers[-1].weight.grad.abs().max() > 0
    with torch.no_grad():
        gate.layers[-1].weight.normal_()
    weight = gate.coefficients(data)
    assert (weight >= 0).all() and (weight <= 1).all()
    changed = Evidence.from_table(h, z.flip(1), 2 - y, count.flip(0))
    torch.testing.assert_close(gate(data), gate(changed), rtol=8e-5, atol=3e-5)
    keep = torch.cat((torch.arange(k), torch.tensor([92, 107, 83])))
    subset = Evidence.from_table(h[keep], z[keep], y, count)
    torch.testing.assert_close(gate(data)[:, keep], gate(subset), rtol=1e-4, atol=2e-5)
    with pytest.raises(ValueError):
        PosteriorGate(limit=.6)


def test_padding_does_not_change_nontrivial_gain(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _selective_posterior_gate import Evidence, PosteriorGate

    h, z, y, count = _task()
    ref = Evidence.from_table(h, z, y, count)
    gate = PosteriorGate()
    with torch.no_grad():
        gate.layers[-1].weight.normal_()
    padded = Evidence.prepare(
        F.pad(z[None], (0, 7)), F.pad(ref.predicted, (0, 7)), F.pad(ref.write, (0, 0, 0, 7)),
        y[None], F.pad(count[None], (0, 7)), torch.tensor([3]),
    )
    torch.testing.assert_close(gate(padded), gate(ref))
    assert torch.isfinite(padded.features).all()


@pytest.mark.parametrize("blocks", [0, 2])
def test_gradient_scope_and_teacher_shape(monkeypatch, blocks):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _selective_posterior_gate import Evidence, PosteriorGate
    from train_selective_gate import Head

    model = TabICL(max_classes=10, embed_dim=16, col_num_blocks=2, col_nhead=2, col_num_inds=8, row_num_blocks=2,
                   row_nhead=2, row_num_cls=2, icl_num_blocks=3, icl_nhead=2).eval().requires_grad_(False)
    pred = model.icl_predictor
    for layer in pred.tf_icl.blocks[:blocks]:
        layer.requires_grad_(True)
    head = Head(pred, PosteriorGate(), 2)
    h, z, y, count = _task()
    data = Evidence.from_table(h, z, y, count)
    logits, hidden = head(h[None], y[None], data)
    assert hidden.shape == (1, len(y), 32) and logits.shape == (1, len(h) - len(y), 10)
    logits.square().mean().backward()
    assert any(p.grad is not None for p in head.reader.parameters())
    for index, layer in enumerate(pred.tf_icl.blocks):
        assert any(p.grad is not None for p in layer.parameters()) == (index < blocks)
    assert not any(p.grad is not None for p in pred.y_encoder.parameters())
