"""A800: python -m pytest tests/test_selective_diversity.py."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp, softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from report_selective_diversity import _breakdown, _pair, _summary


def _metrics(labels: np.ndarray) -> pd.DataFrame:
    rng = np.random.default_rng(228)
    base, on, mem, bare, full = rng.normal(size=(5, 32, 4))
    shift = rng.normal(size=4)
    raw = dict(columns=base, both=on, shallow=mem, subset=bare, columnsfix=base + shift,
               shift=on + shift, count=bare + shift, dense=full)
    for name, source in (("late", "columnsfix"), ("dual", "shift"), ("only", "count"), ("fullblend", "dense")):
        raw[name] = .75 * raw[source] + .25 * mem
    losses = {k: logsumexp(v, axis=1) - v[np.arange(len(v)), labels] for k, v in raw.items()}
    score = pd.DataFrame(losses).sub(losses["dense"], axis=0)
    gap = -np.log((softmax(on + shift, axis=1) ** .75 * softmax(mem, axis=1) ** .25).sum(1))
    np.testing.assert_allclose(_breakdown(score).gap_on, gap)
    return score.drop(columns="dense")


def test_fixed_distributions_label_cancellation() -> None:
    a = _breakdown(_metrics(np.zeros(32, dtype=int)))
    b = _breakdown(_metrics(np.arange(32) % 4))
    assert (a.gap_on >= 0.).all() and (a.gap_off >= 0.).all()
    np.testing.assert_allclose(a.lost_diversity, b.lost_diversity, atol=1.e-12)
    assert not np.allclose(a.damping, b.damping)
    np.testing.assert_allclose(a.blended, .75 * a.adjusted + a.lost_diversity)


def test_coverage_and_ordered_ids() -> None:
    score = _metrics(np.zeros(32, dtype=int))
    rows = []
    for i in range(2):
        for method, value in score.iloc[i].items():
            rows.append(dict(point=method, sample_seed=17, reference="dense", n=19000,
                             suite="talent", family="x", strict_source=True, profile="1/4",
                             active_sha="abc", dataset=str(i), row_key=str(i), split="0",
                             d_logloss=value, d_auc=0.))
    frame = pd.DataFrame(rows)
    summary, table = _summary(_pair(frame), 50)
    assert len(table) == 2 and set(summary.units) == {2}
    with pytest.raises(ValueError):
        _pair(frame.iloc[:-1])
    frame.loc[0, "active_sha"] = "other"
    with pytest.raises(ValueError):
        _pair(frame)
