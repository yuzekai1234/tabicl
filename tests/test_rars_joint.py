"""A800 tests for the research scripts. Requires CatBoost and the frozen benchmark environment."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("catboost")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="A800 GPU integration checks")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import _rars_joint as joint
    from _rars_thin import thin
    from study_rars_joint import _marginal, _views, paper, _bounded
finally:
    sys.path.pop(0)


# ---- Same quota, same seed, non-increasing objective
def test_rars_matching():
    gen = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(543, 11, generator=gen, device="cuda")
    y = torch.arange(len(x), device=x.device) % 7
    initial = torch.arange((len(x) + 3) // 4, device=x.device)
    ids, cost = thin(x, y, initial, 321)
    repeat, _ = thin(x, y, initial, 321)
    assert torch.equal(ids, repeat)
    assert ids.unique().numel() == len(initial) and cost > 0
    assert torch.equal(y[ids].sort().values, y[initial].sort().values)
    z = ((x - x.mean(0)) / x.std(0).clamp_min(.01)).clamp(-3., 3.) / x.shape[1]**.5
    v = z @ torch.randn(11, 128, generator=gen.manual_seed(321), device=x.device)
    phi = torch.cat((v, v.sin(), v.cos()), dim=1)
    for c in y.unique():
        target = phi[y == c].mean(0)
        before = (phi[initial[y[initial] == c]].mean(0) - target).norm()
        after = (phi[ids[y[ids] == c]].mean(0) - target).norm()
        assert after <= before + 1.e-5


def test_rars_joint_marginal():
    prob = torch.tensor([[.45, .05, .05, .45], [.05, .45, .45, .05]], device="cuda")
    for mapping in [[0, 0, 1, 1], [0, 1, 0, 1]]:
        p = _marginal(prob.log(), torch.tensor(mapping, device="cuda"), 2).exp()
        torch.testing.assert_close(p, torch.full_like(p, .5))
    native = _marginal(prob.log(), torch.arange(4, device="cuda"), 4)
    torch.testing.assert_close(native.exp(), prob)


def test_rars_calibration_permutation():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(251, 3, 6))
    labels = rng.integers(0, 3, len(z))
    q = rng.normal(size=(11, 3, 6))
    counts = np.array([200, 100, 130])
    bill = joint.Bill()
    a, weights = joint.calibrate(z, labels, q, counts, bill)
    perm = np.array([1, 2, 0])
    b, other = joint.calibrate(z[:, perm], np.argsort(perm)[labels], q[:, perm], counts[perm], joint.Bill())
    np.testing.assert_allclose(weights, other, atol=1.e-6)
    np.testing.assert_allclose(a[:, perm], b, atol=1.e-6)
    assert bill.matrix > 0 and np.all((0 <= weights) & (weights <= 3))


@torch.no_grad()
def test_rars_query_isolation():
    """Check that unrelated queries cannot change anchor choice, calibration, or predictions."""
    import study_rars_joint as run

    task = min(paper._tasks(None), key=lambda d: d["size"])
    config = argparse.Namespace(suite="tabarena", train_cap=0, query_cap=0, tabarena_repeats=1)
    split, x, y, q, *_ = next(run.scale._tables(config, task))
    classes, index = np.unique(y, return_inverse=True)
    with _bounded(), pytest.MonkeyPatch.context() as patch:
        patch.setattr(paper.sources, "Source", paper.Screen)
        def predict(query):
            views = _views(x, y, query, classes)
            return next(run._predict(views, torch.as_tensor(index, device="cuda"), len(classes), task["dataset"], split))

        one, a = predict(q.iloc[:16])
        two, b = predict(q.iloc[:16].iloc[::-1])
        assert one["assigned"] == two["assigned"]
        np.testing.assert_allclose(one["weights"], two["weights"], atol=1.e-7)
        for arm in a:
            torch.testing.assert_close(a[arm].softmax(1), b[arm].flip(0).softmax(1), rtol=.001, atol=.001)
        three, c = predict(q.iloc[:32])
        assert three["assigned"] == one["assigned"]
        torch.testing.assert_close(a["proposed"].softmax(1), c["proposed"][:16].softmax(1), rtol=.005, atol=.005)
