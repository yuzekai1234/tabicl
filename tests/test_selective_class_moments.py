"""A800: python -m pytest tests/test_selective_class_moments.py."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_moments import ClassMoments, GlobalEvidence
from _selective_key_memory import KeyMemory
from study_selective_class_moments import MODES, RULES


def _sample() -> tuple:
    g = torch.Generator().manual_seed(264)
    x = torch.randn(130, 7, generator=g)
    y = torch.randint(3, (130,), generator=g)
    return x, y


def test_explicit_within_class_likelihood() -> None:
    raw, y = _sample()
    model = ClassMoments.fit(raw, y, 4)
    z = (raw.double() - model.center) / model.scale
    n, d = z.shape
    scatter = []
    for j in range(4):
        rows = torch.cat((z[y == j], z.new_zeros(1, d)), 0)
        mu = rows.mean(0)
        torch.testing.assert_close(model.means[j], mu)
        scatter.append((rows - mu).T @ (rows - mu))
    shared = sum(scatter) / n
    a, b = model.raw(raw[:12])
    for i, ridge in enumerate((1.e-6, d / n)):
        eye = torch.eye(d, dtype=torch.float64)
        for j in range(4):
            weight = torch.linalg.inv(shared + ridge * eye) @ model.means[j]
            expected = (z[:12] - model.means[j] / 2) @ weight
            torch.testing.assert_close(a[i, :, j], expected)
            local = (scatter[j] + (d + 1) * shared) / (int((y == j).sum()) + d + 1) + ridge * eye
            x = z[:12] - model.means[j]
            explicit = -.5 * ((x @ torch.linalg.inv(local) * x).sum(1) + torch.logdet(local))
            torch.testing.assert_close(b[i, :, j], explicit)


def test_linear_contrast_survives_near_duplicate_columns() -> None:
    x, y = _sample()
    a = x[:, 0]
    x[:, 1] = a + y * .002
    query = torch.stack((a, x[:, 1], x[:, 1], a * 0), 1)
    model = ClassMoments.fit(query, y, 3)
    score = model.read(query)
    assert score.shape == (len(y), 3, 4) and torch.isfinite(score).all()
    assert (score[:, :, 0].argmax(1) == y).float().mean() > .9
    torch.testing.assert_close(score[:3], model.read(query[:3]))


def test_constant_features_and_missing_class() -> None:
    x, y = _sample()
    x[:] = 2.
    reader = ClassMoments.fit(x, y, 4)
    out = reader.read(x)
    assert out.isfinite().all() and out.abs().max() < 1.e-5


def test_feature_affine_and_label_permutation_invariance() -> None:
    x, y = _sample()
    p = torch.tensor([2, 0, 1])
    scale = torch.tensor([1., 2., -4., .5, 8., 16., -2.])
    z = x * scale
    f, g = ClassMoments.fit(x, y, 3), ClassMoments.fit(z, p[y], 3)
    torch.testing.assert_close(f.read(x), g.read(z)[:, p], atol=1.e-5, rtol=1.e-5)


def test_merged_width_and_invalid_rows() -> None:
    x, y = _sample()
    m = ClassMoments.fit(x, y, 3)
    lookup = KeyMemory.fit(x, y, 3)
    combined = GlobalEvidence(m, lookup.prior, lookup)
    assert len(RULES) == 2 * len(MODES) == len(set(RULES))
    assert combined.width == 4 + lookup.width
    torch.testing.assert_close(combined.read(x)[:, :, :4], m.read(x))
    torch.testing.assert_close(combined.read(x)[:, :, 4:], lookup.read(x))
    with pytest.raises(ValueError):
        ClassMoments.fit(x[:5], y, 3)
    with pytest.raises(ValueError):
        m.read(x[:, 1:])
