"""A800: python -m pytest tests/test_selective_components.py."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from report_selective_components import MASKS, _effects, _paired, _summarize


def _grid() -> pd.DataFrame:
    rows = []
    for name in ("first", "second"):
        for seed in [17, 71]:
            for split in (["0"] if name == "first" else ["1", "2", "3"]):
                for idx, method in enumerate(MASKS):
                    value = float(idx) if name == "first" else -float(idx) / 2.
                    rows.append(dict(
                        suite="tabarena", dataset=name, strict_source=True, family=1, profile="1/4", point=method,
                        n=40000, reference="dense", split=split, sample_seed=seed, row_key=name + split,
                        active_sha=str(seed), d_auc=value, d_logloss=-value, d_brier=.002, d_acc=value,
                    ))
    return pd.DataFrame(rows)


def test_equal_weight_and_efficiency() -> None:
    summary, _ = _summarize(_paired(_grid()), 100)
    effects = summary.set_index("effect")
    assert effects.at["column", "units"] == 2
    for label, expected in {"column": .25, "write": .5, "output": 1., "total": 1.75}.items():
        assert np.isclose(effects.at[label, "d_auc"], expected)
        assert np.isclose(effects.at[label, "d_logloss"], -expected)
        assert np.isclose(effects.at[label, "d_brier"], 0.)


def test_pair_and_three_way_interaction_share() -> None:
    x = np.zeros((2, 8))
    x[0, 7] = 6.
    x[1, 6:] = 4.
    values = _effects(x)
    np.testing.assert_allclose(values["column"], [2., 0.])
    np.testing.assert_allclose(values["output"], [2., 2.])
    np.testing.assert_allclose(values["write"], [2., 2.])
    np.testing.assert_allclose(values["interaction_write_output"], [3., 4.])


@pytest.mark.parametrize("change", ["missing", "repeat", "wrong_id", "nan"])
def test_invalid_grid(change: str) -> None:
    img = _grid()
    if change == "missing":
        img = img.iloc[1:]
    if change == "repeat":
        img = pd.concat([img, img.iloc[:1]])
    if change == "wrong_id":
        img.loc[0, "active_sha"] = "unpaired"
    if change == "nan":
        img.loc[0, "d_auc"] = np.nan
    with pytest.raises(ValueError):
        _paired(img)
