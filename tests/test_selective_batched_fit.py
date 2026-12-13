"""A800: python -m pytest tests/test_selective_batched_fit.py."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_batched_fit import _fit, _readers, compact_fit
from tabicl._model import _anchor_fold as fold
from tabicl._model import _anchor_groups as groups


# ---- Direct double-precision reference. A serial float32 line search can
# itself stop early when adjacent Newton candidates tie at working precision.
def _reference(terms, labels, visible, omitted):
    c = len(omitted)
    x, y = terms[visible].double(), labels[visible]
    count = torch.bincount(y, minlength=c)
    total = omitted.double() + len(labels) * count.double() / len(y)
    weight = (total / count.clamp_min(1))[y]
    weight /= weight.mean()
    center = x.mean(0)
    offset = fold._center((total + 1.).log())
    basis = torch.eye(c, device=x.device, dtype=x.dtype) - 1. / c
    design = torch.cat((basis.expand(len(y), -1, -1), x - center), 2)
    coeff = fold._newton(design, y, offset, weight, 24.)
    return fold._center(offset + basis @ coeff[:c] + (terms.double() - center) @ coeff[c:]).float()


# ---- Within numerical precision, compare every visible row against an independent fit.
@pytest.mark.parametrize("n,c", [(9, 2), (517, 4), (1024, 10), (129, 3)])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_batched_regressions(n, c, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA needed")
    gen = torch.Generator(device=device).manual_seed(71)
    terms = torch.randn(3, n, c, 13, generator=gen, device=device)
    labels = torch.randint(c, (n,), generator=gen, device=device)
    omitted = torch.arange(c, device=device) * 301
    labels[:min(n, 32)] = 0
    visible = torch.ones((3, n), device=device, dtype=torch.bool)
    visible[0, n // 2:] = False
    visible[1, :n // 2] = False
    actual = _readers(terms, visible, labels, omitted)
    for j, mask in enumerate(visible):
        expected = _reference(terms[j], labels, mask, omitted)
        torch.testing.assert_close(actual[j].apply(terms[j]), expected, atol=2e-5, rtol=1e-5)
    terms[~visible] = torch.nan
    masked = _readers(terms, visible, labels, omitted)
    for a, b in zip(actual, masked):
        for key in ("weight", "offset", "mean"):
            torch.testing.assert_close(getattr(a, key), getattr(b, key))


def test_batched_no_held_out_path():
    gen = torch.Generator().manual_seed(197)
    x = torch.randn(911, 7, generator=gen)
    labels = torch.randint(3, (len(x),), generator=gen)
    k = 289
    options = (x[k:], labels[k:], 3, 67, "none", 2)
    ref = fold.FoldPrior.fit(*options, (x[:k], labels[:k]))
    fit = _fit(*options, (x[:k], labels[:k]))
    torch.testing.assert_close(fit.active, ref.active, atol=5e-4, rtol=1e-4)
    torch.testing.assert_close(fit.read(x[:7]), ref.read(x[:7]), atol=5e-4, rtol=1e-4)
    held = fit.order.tensor_split(2)[0]
    labels[held] = (labels[held] + 1) % 3
    other = _fit(*options, (x[:k], labels[:k]))
    torch.testing.assert_close(fit.active[held], other.active[held])


def test_column_reuse_guard():
    gen = torch.Generator().manual_seed(123)
    x, y = torch.randn(301, 4, generator=gen), torch.randint(3, (301,), generator=gen)
    original = fold.column_scale_gain
    with compact_fit(True, True):
        first = groups.column_scale_gain(x, y, 3, 2)
        assert first is fold.column_scale_gain(x, y, 3, 2)
        with pytest.raises(ValueError):
            fold.column_scale_gain(x.clone(), y, 3, 2)
    assert original is fold.column_scale_gain


@pytest.mark.parametrize("pairs,moments", [(False, False), (True, False), (False, True), (True, True)])
def test_batched_optional_terms_and_hidden_labels(pairs, moments):
    gen = torch.Generator().manual_seed(223)
    x = torch.randint(9, (1033, 6), generator=gen).float()
    labels = torch.randint(3, (len(x),), generator=gen)
    k = 311
    config = dict(exact_pairs=pairs, class_moments=moments)
    options = (x[k:], labels[k:], 3, 113, "none", 0, (x[:k], labels[:k]))
    reference = fold.FoldPrior.fit(*options, **config)
    with compact_fit(False, True):
        fit = fold.FoldPrior.fit(*options, **config)
        held = fit.order.tensor_split(2)[0]
        labels[held] = (labels[held] + 1) % 3
        other = fold.FoldPrior.fit(*options, **config)
    torch.testing.assert_close(fit.active[held], other.active[held])
    assert (fit.dictionary is not None) == (pairs or moments)
    torch.testing.assert_close(fit.read(x[:10]), reference.read(x[:10]), atol=5e-4, rtol=1.e-4)
    torch.testing.assert_close(fit.active, reference.active, atol=5e-4, rtol=1.e-4)
