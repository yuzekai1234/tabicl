"""Check the independently metered estimator and repeat decision."""

import numpy as np
import pandas as pd
import pytest
import torch

from _rars_matched_folds import Queries, candidates
import _rars_rei_recipe as recipe
from _rars_unified import EvidenceField
import report_rars_fold_repeat as reporter
from study_rars_fold_work import update


# ---- Exact agreement with the intervention run
@pytest.mark.parametrize("k,d", [(6, 32), (31, 64), (65, 64), (129, 64)])
def test_metered_update(k: int, d: int) -> None:
    q, m = 17, 5
    rng = torch.Generator().manual_seed(k)

    def draw(rows: int) -> torch.Tensor:
        return torch.randn(rows, m, generator=rng)

    x = torch.randn(k+q, d, generator=rng)
    field = EvidenceField(draw(k+q), torch.randperm(k, generator=rng))
    queries = Queries((draw(q), draw(q)), (draw(q), draw(q)))
    arms = dict(candidates(x, field, queries, recipe.LAMBDA, []))
    measured = update(x, field, queries)
    assert torch.equal(measured, arms["matched"])
    assert torch.equal(measured[:k], arms["old"][:k])


def test_billing() -> None:
    row = {k: 2 for k in reporter.META}
    data = dict(row, views=1, worker="code", index=17, suffix="1",
                bill={k: {"matmul": i+1, "solve": 8} for i, k in enumerate(("common", "extra", "base0", "joint0"))})
    charges = reporter._charges(data, row, 17, "1", "code")
    assert charges["added_matmul"] == 3
    assert charges["original_solve"] == 16
    assert charges["match_solve"] == 24
    with pytest.raises(ValueError):
        reporter._charges(data, row, 17, "1", "bad")
    data["bill"].pop("joint0")
    with pytest.raises(ValueError):
        reporter._charges(data, row, 17, "1", "code")


def test_preregistered_conditions() -> None:
    raw = [dict(band=band, metric=m, period=period, contrast="fixed60", arm=arm, gain=1., wins=3, losses=2)
           for band, m in (("tabarena", "auc"), ("tabarena", "accuracy"),
                           ("tabarena", "logloss"), ("talent", "accuracy"))
           for arm in ("matched", "vs_swapped") for period in ("repeat", "all")]
    frame = pd.DataFrame(raw)
    assert reporter._decision(frame)["advance"]
    mask = (frame.arm == "matched") & (frame.period == "all") & (frame.metric == "auc")
    frame.loc[mask, "gain"] = -np.finfo(float).eps
    assert not reporter._decision(frame)["advance"]
