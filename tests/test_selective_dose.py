"""A800: python -m pytest tests/test_selective_dose.py."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from report_selective_dose import COMMON, EXPERIMENTS, _combine, _summarize


def _make() -> dict:
    data = {}
    for label, modes in EXPERIMENTS.items():
        rows = []
        for dataset, size, gain in [("A", 1, .2), ("B", 3, .8)]:
            for split in range(size):
                for tag in sorted(set(modes + COMMON)):
                    dose = (gain if tag == "resolution" else 1.) * .1
                    rows.append(dict(
                        suite="tabarena", family=dataset, dataset=dataset, strict_source=True, row_key=dataset + str(split),
                        n=24000, q=6000, trial=17, split=split, profile="1/4", active_sha="identical",
                        tag="late" if tag == "off" else tag,
                        auc=.84 if tag == "off" else .84 + gain / 100., logloss=.4,
                        support_variation=gain**2, query_variation=gain**2, support_dose=dose, query_dose=dose,
                        marginal=gain, conditional=gain, coefficient=gain, linear=gain, reliability=gain,
                    ))
        data[label] = pd.DataFrame(rows)
    return data


def test_average_after_folds_and_rank_direction() -> None:
    rows = _combine(_make(), "columns")
    summary, tables = _summarize(rows)
    assert len(summary) == 12 and len(tables) == 24
    assert np.allclose(summary.effect, .5)
    assert np.allclose(summary.rank_marginal, 1.)
    assert summary.loc[summary.method.eq("dual"), "rank_support_dose"].isna().all()
    assert np.isclose(summary.loc[summary.method.eq("resolution"), "query_dose"].iloc[0], .05)


@pytest.mark.parametrize("bad", ["ids", "scores", "energy"])
def test_reject_changed_controls(bad: str) -> None:
    data = _make()
    if bad == "ids":
        data["walk"]["active_sha"] = "different"
    elif bad == "scores":
        data["gate"]["auc"] += .02
    else:
        data["signal"].loc[data["signal"].tag.eq("resolution"), "query_dose"] = .13
    with pytest.raises((ValueError, AssertionError)):
        _combine(data, "columns")
