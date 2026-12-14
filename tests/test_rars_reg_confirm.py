"""Run on A800 with pytest tests/test_rars_reg_confirm.py."""

import numpy as np
import pandas as pd
import torch

from _rars_reg_reader import Evidence
from report_rars_reg_confirm import _seeds, _summary, _tables, advance, contrasts
from study_rars_reg_confirm import PRIMARY, mix


# ---- Fixed donors and independent promotion conditions
def test_shared_donor_weight() -> None:
    rng = np.random.default_rng(73)
    f = rng.normal(size=12)
    read = Evidence(torch.ones(25), torch.arange(13), f, rng.random(12), .6, {"only": 1.}, {})
    raw, written, width, changed = rng.normal(size=(4, 12))
    result, aux = mix(written, np.abs(changed), raw, np.abs(width), read)
    assert aux["w0"] != aux["w1"]
    np.testing.assert_allclose((result["late"]-raw)/(f-raw), (result["fixed"]-written)/(f-written))
    np.testing.assert_allclose((result["matched"]-raw)/(f-raw), (result["proposed"]-written)/(f-written))


def test_gate_is_one_predeclared_candidate() -> None:
    cols = ["protocol", "control", "method"]
    names = [("paper", "proposed", PRIMARY+"_proposed"), ("single", "proposed", PRIMARY+"_proposed"),
             ("paper", PRIMARY+"_late", PRIMARY+"_fixed")]
    panel = pd.DataFrame(names, columns=cols).assign(scope="all", rmse_pct_delta=1., rmse_pct_median=.1,
                                                   wins=11, losses=8, rmse_pct_loo_low=.01)
    assert advance(panel)
    assert not advance(panel.assign(rmse_pct_loo_low=-.01))
    assert not advance(panel.assign(method=panel.method.str.replace(PRIMARY, "read_equal")))
    pairs = contrasts(("frozen", PRIMARY))
    assert (PRIMARY+"_fixed", "frozen_fixed") in pairs


def test_report_averages_errors_before_ratios() -> None:
    from report_rars_reg_confirm import METRICS

    data = []
    for name in ("a", "b"):
        for method, values in (("full", (1.,)), ("late", (4., 2., 1.)), ("fixed", (1., 2., 2.))):
            for i, x in enumerate(values):
                fields = {key: 1. for key in METRICS}
                fields.update(rmse=x, n=40, q=3, k=10)
                data.append(dict(suite="check", protocol="paper", name=name, split="0", method=method, trial=str(i),
                                 **fields))
    raw = pd.DataFrame(data)
    table = _tables(raw)
    stats = _summary(table)
    np.testing.assert_allclose(stats[stats.method == "fixed"].median_ratio, 5./3.)
    result = _seeds(raw, [("late", "fixed")], "trial")
    np.testing.assert_allclose(result.gain, [75., 0., -100.])
