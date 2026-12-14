"""A800: python -m pytest tests/test_selective_label_space.py."""

from pathlib import Path
import sys

import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_paired_run import _audit, _compare
from study_selective_label_space import RULES, _directions, _edits, _project


def _fixture() -> tuple:
    g = torch.Generator().manual_seed(35)
    d = torch.randn(15, 23, generator=g)
    scores = torch.randn(15, 4, generator=g)
    order = torch.randperm(9, generator=g)
    weight = torch.randn(4, 23, generator=g)
    labels = torch.randint(4, (9,), generator=g).float()
    args = d, scores, order, weight, labels, 1
    rows = {name: edit for name, edit, _ in _edits(*args)}
    assert set(rows) == set(RULES)
    return d, scores, order, weight, labels, rows


def test_projection_and_geometry() -> None:
    d, _, _, w, _, r = _fixture()
    torch.testing.assert_close(r["parallel"] + r["orthogonal"], d)
    torch.testing.assert_close(r["orthogonal"] @ (w[1:] - w[0]).T, torch.zeros(15, 3), atol=4e-6, rtol=0.)
    torch.testing.assert_close(r["rotate"] @ r["rotate"].T, d @ d.T)
    torch.testing.assert_close(r["dirboth"].norm(dim=1), d.norm(dim=1))
    torch.testing.assert_close(r["dirq"] + r["dirk"], r["dirboth"])
    assert _project(d, torch.ones_like(w)).count_nonzero() == 0
    repeated = w.clone()
    repeated[2:] = w[1]
    u = w[1] - w[0]
    torch.testing.assert_close(_project(d, repeated), (d @ u)[:, None] * u / u.square().sum())


@pytest.mark.parametrize("p", [25, 50, 100])
def test_changes_represent_soft_targets(p: int) -> None:
    d, z, _, w, y, r = _fixture()
    one_hot = torch.nn.functional.one_hot(y.long(), 4).float()
    a, k = p / 100, len(y)
    target = ((1 - a) * one_hot + a * z[:k].softmax(1)) @ w
    for tag in ("", "query"):
        delta = r[f"soft{p}" + tag]
        torch.testing.assert_close(w[y.long()] + delta[:k], target)
        torch.testing.assert_close(delta[k:], d[k:] if tag else torch.zeros_like(d[k:]))


def test_no_cross_fold_or_query_normalization() -> None:
    d, z, order, w, y, rows = _fixture()
    a, b = order.tensor_split(2)
    z[b] *= -20
    z[len(y):] = 5.
    actual = _directions(d, z, order, w)
    torch.testing.assert_close(actual[a], rows["dirboth"][a])
    z[-1] *= 100
    torch.testing.assert_close(actual[:-1], _directions(d, z, order, w)[:-1])


def test_diagnostics_checked_for_each_trial() -> None:
    cols = dict(suite="a", dataset="b", split="0", row_key="fold", n=20, q=4, k=5, profile="1/4", trial=17,
                active_sha="x", auc=.8, logloss=.4, acc=.6, brier=.2, ece=.05, tail_logloss=.3, fraction=.25,
                state_ratio=.4, total_pairs=.1)
    rows = [dict(cols, strategy="dense", k=20, trial=-1, profile="full", active_sha="full")]
    rows += [dict(cols, strategy="sample_" + tag) for tag in ("late", "dual", "soft")]
    raw = pd.DataFrame(rows)
    shared = ("late", "dual")
    args = (raw.iloc[:3], (*shared, "soft"), shared, dict(sample_seeds=[17], profiles=["1/4"]))
    assert len(_audit(raw, *args)) == 3
    assert len(_compare(raw, shared)) == 7
    raw.loc[3, "active_sha"] = "wrong"
    with pytest.raises(ValueError):
        _audit(raw, *args)
