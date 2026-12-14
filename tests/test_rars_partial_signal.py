"""A800. python -m pytest tests/test_rars_partial_signal.py"""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import _rars_rei_recipe as recipe
from _rars_partial_reads import categorical, continuous
from _rars_partial_signal import candidates, partial
from _rars_unified import EvidenceField


# ---- Verify the conditional prediction exactly by solving a larger system independently
@pytest.mark.parametrize("n,d", [(10, 24), (35, 9), (32, 32)])
def test_rars_partial_normal_equations(n: int, d: int) -> None:
    gen = torch.Generator().manual_seed(2178)

    def random(rows: int, cols: int) -> torch.Tensor:
        return torch.randn(rows, cols, dtype=torch.float64, generator=gen)

    x, z, y = random(n, d), random(n, 7), random(n, 5)
    z[:, 5] = z[:, 1]
    law = partial(x, z, y)
    space = torch.cat((x, z), 1)
    penalty = torch.cat((law.rho.expand(d), law.tau.expand(7)))
    fit = torch.linalg.solve(space.T@space+torch.diag(penalty), space.T@y)
    xx, tt = random(4, d), random(4, 7)
    expected = torch.cat((xx, tt), 1)@fit - xx@law.native
    torch.testing.assert_close(law.signal, fit[d:], atol=1.e-12, rtol=1.e-10)
    torch.testing.assert_close((tt-xx@law.link)@law.signal, expected, atol=1.e-12, rtol=1.e-10)


def test_rars_partial_receiver_does_not_use_own_target() -> None:
    gen = torch.Generator().manual_seed(112)
    order = torch.randperm(23, generator=gen)
    first, second = order.tensor_split(2)
    hidden = torch.randn(51, 32, generator=gen)
    z, target = torch.randn(51, 12, generator=gen), torch.randn(23, 3, generator=gen)
    field = EvidenceField(z, order)
    refs = [torch.randn(len(k), 12, generator=gen) for k in (second, first, order)]
    controls = dict(candidates(hidden, field, target, refs, 4.))
    assert torch.equal(controls["old"], recipe.update(hidden, field))
    target[first] *= -100.
    hidden[-1] += 10.
    z[-1] += 10.
    altered = dict(candidates(hidden, field, target, refs, 4.))
    for key, data in controls.items():
        assert torch.equal(data[first], altered[key][first]), key
        assert torch.isfinite(data).all()
        if key.endswith("_equal") and key != "blend_equal":
            torch.testing.assert_close(data.norm(dim=1), controls["old"].norm(dim=1))
    assert not torch.equal(altered["label"][second], controls["label"][second])


def test_rars_partial_reference_class() -> None:
    gen = torch.Generator().manual_seed(125)
    y, u = torch.arange(21)%3, torch.arange(48)%3
    order = torch.randperm(len(y), generator=gen)
    first, _ = order.tensor_split(2)
    obs = [[torch.randn(n, 3, d, generator=gen) for d in (2, 2, 1, 3, 2)] for n in (28, 48, 7)]

    def run(z: torch.Tensor) -> tuple[torch.Tensor, list]:
        labels = torch.cat((z, u))
        score = recipe.calibrate(z, u, order, obs)
        field = recipe.categorical(labels, z, score, order)
        _, refs = categorical(labels, z, u, score, field, obs)
        return field.scores, refs

    a, r = run(y)
    # Preserve empirical prevalence, the one global training statistic visible to the class adapter.
    y[first] = y[first.roll(3)]
    b, s = run(y)
    assert torch.equal(r[0], s[0]) and torch.equal(a[first], b[first])
    assert not torch.equal(r[1], s[1])
    assert r[2].size() == (len(y), 15)


def test_rars_partial_reference_regression() -> None:
    gen = torch.Generator().manual_seed(41)
    k = 19
    order = torch.randperm(k, generator=gen)
    a, b = order.tensor_split(2)
    raw = torch.randn(24, 4, dtype=torch.double, generator=gen)
    w = torch.randn(3, 4, dtype=torch.double, generator=gen).softmax(1)
    pred = raw.new_empty(24)
    for dst, coef in zip((a, b, slice(k, None)), w, strict=True):
        pred[dst] = raw[dst]@coef
    field = recipe.real_field(pred.float(), order, 1., recipe.KERNEL)
    y = torch.arange(k, dtype=torch.float32)
    truth, refs = continuous(y, 0., 1., field, raw, w)
    torch.testing.assert_close(truth[:, 0], y)
    for ref, indices, coef in zip(refs, (b, a, order), w, strict=True):
        torch.testing.assert_close(ref[:, 0], (raw[indices]@coef).float())
    with pytest.raises(AssertionError):
        continuous(y, 0., 1., field, raw, w.roll(1, dims=0))
