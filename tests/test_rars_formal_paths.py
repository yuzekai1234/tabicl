"""A800. python -m pytest -q tests/test_rars_formal_paths.py"""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_path_formal import PATHS, describe, paths, pool, target_change
from _rars_routes import MEASURES
from tabicl._model.learning import ICLearning


# ---- Recover native endpoints and verify diagnostic measurements are observational
def test_rars_official_intervention() -> None:
    torch.manual_seed(922)
    model = ICLearning(3, 3, 16, 12, 2, 24, zero_init=False).eval()
    active, h = torch.randn(1, 6, 16), torch.randn(1, 11, 16)
    delta, moments = .4*torch.randn_like(h), torch.randn(6, 2)
    native = torch.cat((active, h[:, 6:]), dim=1)

    def finish(x: torch.Tensor) -> torch.Tensor:
        return x[:, 6:]

    out, record = paths(model, active, h, delta, moments, finish, False)
    other, _ = paths(model, active, h, delta, 5.*moments, finish, False)
    assert tuple(out) == PATHS and len(out) == 12
    for name in PATHS:
        assert torch.equal(out[name], other[name])
    for name, x in (("off", native), ("on", native+delta)):
        with torch.no_grad():
            ref = model._icl_predictions_repr_cache(x, 6)
        torch.testing.assert_close(out[name], ref[:, 6:])
    observation = pool([record, record])
    rng = np.random.default_rng(71)
    loss = rng.normal(size=(len(PATHS), 5))**2
    y = rng.normal(size=11)
    data = describe(6, 5, observation, y, loss, True)
    assert np.shape(data["layers"]) == (2, 12, len(MEASURES))
    assert len(data["association"]) == 18 and data["queries"] == 5
    flat = describe(6, 5, observation, y, loss*0., True)
    assert all(v is None for v in flat["association"].values())
    with pytest.raises(ValueError, match="positions|samples"):
        pool([record, dict(record, ids=record["ids"]+1)])
    with pytest.raises(ValueError, match="sample"):
        describe(6, 5, dict(observation, ids=observation["ids"][::-1].copy()), y, loss, True)


# ---- Changing attention mass is not equivalent to changing the class predicted by the network
def test_rars_formal_class_association() -> None:
    rng = np.random.default_rng(72)
    p = rng.random((12, 11, 5))
    p /= p.sum(2, keepdims=True)
    y = rng.integers(5, size=11)
    target = np.eye(5)[y]
    delta, baseline = target_change(dict(base_mass=p, mass=target-p), y, False)
    np.testing.assert_allclose(delta+baseline, 1.)
    with pytest.raises(ValueError):
        target_change(dict(base_mass=p, mass=target-p), y+5, False)


def test_rars_formal_moment_association() -> None:
    rng = np.random.default_rng(73)
    z, y = rng.normal(size=20), rng.normal(size=11)
    weights = rng.random((2, 12, 11, 20))
    weights /= weights.sum(-1, keepdims=True)
    distance = (y[:, None]-z[None, :])**2
    expected = -(weights*distance).sum(-1)
    base, new = weights @ np.stack([z, z*z], 1)
    move, initial = target_change(dict(base_mass=base, mass=new-base), y, True)
    np.testing.assert_allclose(initial, expected[0])
    np.testing.assert_allclose(initial+move, expected[1])

# ---- Synthetic table ledgers exercise group weighting independent of the neural intervention
def test_rars_formal_signs_and_fixed_denominator() -> None:
    import pandas as pd
    from report_rars_formal_paths import _effects

    y = pd.DataFrame({key: [8., 12.] for key in PATHS})
    y["off"], y["on"], y["block_a"] = [10., 10.], [5., 15.], [9., 11.]
    out = _effects(y, "rmse")
    np.testing.assert_allclose(out.on, [50., -50.])
    np.testing.assert_allclose(out.need_a, [40., -40.])
    np.testing.assert_allclose(out.phi_a+out.phi_v+out.phi_r, out.on)
    np.testing.assert_allclose(_effects(y, "logloss").on, [5., -5.])
    np.testing.assert_allclose(_effects(y*.01, "acc").on, [-5., 5.])
    with pytest.raises(ValueError, match="Undefined"):
        _effects(y.assign(off=0.), "rmse")


@pytest.mark.parametrize("real", [True, False])
def test_rars_formal_tables_and_associations(real: bool) -> None:
    import pandas as pd
    from _rars_path_formal import LINKS, PREDICTORS
    from report_rars_formal_paths import NATURAL, SEEDS, fold, observations, stability, summarize

    ref_donors = tuple(NATURAL) if real else ("60", "only")
    sizes = (13, 100) if real else (38, 200)
    rows, records = [], []
    for suite, count in zip(("tabarena", "talent"), sizes, strict=True):
        for j in range(count):
            binary = j < 30
            continuous = ("rmse", "r2")
            categorical = ("acc", "auc" if binary else "logloss") if suite == "tabarena" else ("acc",)
            for i in range(30 if suite == "tabarena" else 1):
                split = f"r{i//3}f{i%3}" if suite == "tabarena" else "test"
                for trial in SEEDS:
                    meta = dict(suite=suite, dataset=str(j), trial=trial, split=split,
                                n=40, k=10, q=10, views=1, c=0 if real else (2 if binary else 3))
                    probe = dict(keys=10, queries=10, positions=list(range(20)),
                                 layers=np.zeros((2, 12, len(MEASURES))),
                                 association={s+"_"+t: .1 for s in LINKS for t in PREDICTORS})
                    records.append(dict(**meta, obs=probe))
                    for donor in ref_donors:
                        for metric in (continuous if real else categorical):
                            values = {name: .5 for name in PATHS}
                            values["on"] = .49 if j % 2 else .51
                            rows.append(dict(**meta, donor=donor, metric=metric, **values))
    frame = pd.DataFrame(rows)
    splits, tables = fold(frame, real)
    with pytest.raises(ValueError):
        fold(frame.iloc[1:], real)
    with pytest.raises(ValueError):
        fold(pd.concat([frame, frame.iloc[:1]]), real)
    summary, effects = summarize(tables)
    seed = stability(frame, splits)
    assert set(seed.unit) == {"repeat", "trial", "split"}
    assert set(summary.band) == {"all", "small", "negative", "positive"}
    assert ((summary.wins+summary.ties+summary.losses) == summary.tables).all()
    saved = observations(records, effects, "w0" if real else "60")
    assert len(saved["layers"]) == sum(sizes)*24
    assert np.allclose(saved["associations"].rho_queries, .1)


def test_diagnostic_auc_roundoff() -> None:
    from report_rars_formal_paths import CLASS_ARMS, _checked_values

    original = {tag: dict(acc=.97, auc=1., logloss=.01) for tag in CLASS_ARMS}
    ulp = np.nextafter(1., 2.)
    edge = dict(original, only_r=dict(original["only_r"], auc=ulp))
    values, rounded = _checked_values(edge)
    assert values["only_r_auc"] == 1. and rounded == "only_r" and edge["only_r"]["auc"] == ulp
    for key, val in (("only_r", np.nextafter(ulp, 2.)), ("only_r", -1.e-16), ("only_r", np.nan),
                     ("on", ulp), ("only_on", ulp), ("direct", ulp), ("off", ulp)):
        with pytest.raises(ValueError):
            _checked_values({**original, key: dict(original[key], auc=val)})
