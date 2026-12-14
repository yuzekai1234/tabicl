"""Check selection priority, a sealed decision, and isolation of prediction labels on A800."""

from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from _rars_spline_kernel import MAIN
from report_rars_spline_check import advance
from study_rars_spline_check import PRIMARY, promoted, recombine


# ---- No outcome-dependent replacements
def test_priority() -> None:
    first = {"vs_locked/"+k: k in ("mixed", "main") for k in MAIN}
    groups = {"all": {"rsplk1": dict(first), "rsplk2": dict(first)}}
    assert promoted(groups) == "mixed"
    groups["all"]["rsplk2"]["vs_locked/mixed"] = False
    assert promoted(groups) == "main"
    groups["all"]["rsplk1"]["vs_locked/main"] = False
    with pytest.raises(ValueError):
        promoted(groups)


def test_gate_depends_on_every_constraint() -> None:
    rows = []
    for p, a, b in (("paper", "proposed", PRIMARY+"_proposed"), ("single", "proposed", PRIMARY+"_proposed"),
                    ("paper", PRIMARY+"_late", PRIMARY+"_fixed")):
        rows.append(dict(scope="all", protocol=p, control=a, method=b, rmse_pct_delta=.4, wins=3, losses=1,
                         rmse_pct_loo_low=.2, r2_delta=0.))
    ok = pd.DataFrame(rows)
    assert advance(ok)
    for j, tag in ((0, "wins"), (0, "r2_delta"), (0, "rmse_pct_loo_low"), (1, "rmse_pct_delta"),
                   (2, "rmse_pct_delta")):
        bad = ok.copy()
        bad.loc[j, tag] = -1
        assert not advance(bad)


def test_fold_labels_cannot_change_their_received_inputs() -> None:
    g = torch.Generator().manual_seed(9192)
    y = torch.randn(200, dtype=torch.float64, generator=g)
    basis, full = [torch.randn(n, 23, dtype=y.dtype, generator=g) for n in (230, 30)]
    base = SimpleNamespace(order=torch.arange(200), weights={str(a): 1/22 for a in range(22)})
    read = recombine(base, basis, full, y, {})
    other = recombine(base, basis, -full, y, {})
    assert torch.equal(read.scores, other.scores) and other.risk == read.risk
    for side in base.order.tensor_split(2):
        changed = y.clone()
        changed[side] *= -1.
        revised = recombine(base, basis, full, changed, {})
        assert torch.equal(read.scores[side], revised.scores[side])
