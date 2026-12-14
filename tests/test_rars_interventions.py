"""GPU tests for the matched and crossed diagnostics. Run on A800 after activating tabicl.

    python -m pytest -q tests/test_rars_interventions.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

pytest.importorskip("catboost")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Run classification evaluation on A800")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import audit_rars_interventions as iv
from _rars_value_fixed import fixed_codes, fixed_components, marginal
from _rars_value_write import Head, components, decode, encoded
from report_rars_interventions import effects


# ---- Many-to-one digits must sum over exactly their assigned classes
@pytest.mark.parametrize("c", (11, 22, 46, 100))
def test_fixed_reduction(c):
    gen = torch.Generator(device="cuda").manual_seed(553)
    y = torch.arange(c, device="cuda")
    maps = encoded([(SimpleNamespace(y=y.float()), y)] * 2, y, c)
    reference = torch.randn((427, c), generator=gen, device="cuda")
    p = reference.softmax(1)
    tokens = torch.randn((427, c, 7), generator=gen, device="cuda")
    order = torch.randperm(c, generator=gen, device="cuda")
    views = [Head(t, m, None, None) for t, m in maps]
    original = Head.project
    with fixed_codes(iv):
        assert Head.project is marginal
        assert iv.components is fixed_components
        for h in views:
            a = h.project(p)
            incidence = F.one_hot(h.mapping, 10).double()
            expected = p.double() @ incidence
            torch.testing.assert_close(a.double(), expected, rtol=1.e-6, atol=1.e-8)
            torch.testing.assert_close(h.project(tokens).double(), torch.einsum("ncg,cd->ndg", tokens.double(), incidence),
                                       atol=2.e-6, rtol=2.e-6)
            for _ in range(5):
                assert torch.equal(a, h.project(p))
            basis = torch.randn(10, 64, generator=gen, device="cuda")
            h.dictionary = lambda: basis - basis.mean(0)
            mean, contrast = iv.components(h, y, p, tokens, order)
            b, d = iv.components(h, y, p, tokens, order)
            assert torch.equal(mean, b) and torch.equal(contrast, d)
        fields = [v.project(p).log() for v in views]
        out = decode(views, fields, reference, .60)
        assert torch.equal(out, decode(views, fields, reference, .60))
        torch.testing.assert_close(out.softmax(1), p, atol=1.e-6, rtol=1.e-5)
    assert Head.project is original and iv.components is components


# ---- Contribution controls and shared code
def test_recipient_permutations_and_norm():
    rng = torch.Generator(device="cuda").manual_seed(173)
    k = 51
    a, b = torch.randn(2, k + 8, 43, device="cuda", generator=rng)
    y = torch.arange(k, device="cuda") % 3
    order = torch.randperm(k, generator=rng, device="cuda")
    stats = {}
    rows = dict(iv.variants(a, b, y, order, 173, stats))
    total = rows["proposed"]
    assert torch.equal(rows["support"] + rows["query"], total)
    assert torch.equal(rows["swap_factor"][k:], total[k:])
    assert torch.equal(rows["swap_label"][k:], total[k:])
    assert 0 < stats["swapped"] <= k
    for fold in order.tensor_split(2):
        for arm in ("norm_common", "norm_factor"):
            torch.testing.assert_close(rows[arm][fold].norm(), total[fold].norm(), rtol=1.e-6, atol=1.e-6)
        for label in range(3):
            ids = fold[y[fold] == label]
            assert torch.equal(total[ids].sort(0).values, rows["swap_label"][ids].sort(0).values)
    for arm in ("row_common", "noise"):
        torch.testing.assert_close(rows[arm].norm(dim=1), total.norm(dim=1))
    b[-1] += 100.
    altered = dict(iv.variants(a, b, y, order, 173, {}))
    for key in altered:
        assert torch.equal(rows[key][:-1], altered[key][:-1])


def test_diagonal_and_crossed_accounting():
    gen = np.random.default_rng(777)
    values = {t: gen.normal(size=10) for t in ("late", "query", "support", "proposed", "p25_p25", "p25_p100",
                                              "p100_p100", "p100_p25", "off_p25", "off_p100")}
    result = effects(values)
    np.testing.assert_allclose(result["write"], result["support_share"] + result["query_share"])
    np.testing.assert_allclose(result["read"], result["write_side"] + result["output_side"])
    marginal = values["p100_p100"] - values["p25_p100"]
    np.testing.assert_allclose(result["read_write_given_full_output"], marginal)
    np.testing.assert_allclose(result["write_side"], marginal - .5 * result["write_output_interaction"])
