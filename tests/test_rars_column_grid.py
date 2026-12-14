"""Column intervention grid checks, run with the A800 environment.

    python -m pytest -q tests/test_rars_column_grid.py
"""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_column_mix import GRID, METHODS, scores, select
from _rars_value_write import decode
from report_rars_column_grid import choose


# ---- Exact extremes include the no-fusion decoder for coded classes
@pytest.mark.parametrize("coded", [False, True])
def test_column_decode(coded: bool) -> None:
    vocab = 13 if coded else 5
    u = torch.arange(vocab)
    maps = [u % 10, (u + u//10) % 10] if coded else [u.roll(2)]
    width = 10 if coded else vocab
    rng = torch.Generator().manual_seed(65)

    def head(index: torch.Tensor) -> SimpleNamespace:
        project = torch.nn.functional.one_hot(index, width).float()
        return SimpleNamespace(mapping=index, project=lambda p: p @ project)

    heads = [head(idx) for idx in maps]
    raw = [torch.randn(19, width, generator=rng) for _ in maps]
    direct = torch.randn(19, vocab, generator=rng)
    grid = dict(scores(heads, raw, direct))
    assert tuple(grid) == GRID
    assert torch.equal(grid[0], sum(a[:, idx] for a, idx in zip(raw, maps, strict=True)))
    assert torch.equal(grid[60], decode(heads, raw, direct, .60))
    assert torch.equal(grid[100], direct)


def test_global_tie() -> None:
    assert select(dict.fromkeys(GRID, 1.)) == 60
    assert select({w: int(w not in (50, 70)) for w in GRID}) == 50
    with pytest.raises(ValueError):
        select({60: 0.})
    with pytest.raises(ValueError):
        select({w: np.nan if w == 10 else w for w in GRID})


def test_never_choose_on_arena() -> None:
    combinations = pd.MultiIndex.from_product([range(238), METHODS, GRID], names=["name", "method", "weight"])
    panel = combinations.to_frame(index=False)
    panel["suite"] = np.where(panel.name < 200, "talent", "tabarena")
    panel["logloss"] = (panel.weight-35)**2
    assert set(choose(panel).values()) == {35}
    panel.loc[panel.suite.eq("tabarena"), "logloss"] = np.nan
    assert set(choose(panel).values()) == {35}
    with pytest.raises(ValueError):
        choose(panel.iloc[1:])
    with pytest.raises(ValueError):
        choose(pd.concat((panel, panel.iloc[:1])))


# ---- Calibration is global, controls remain paired, and the favorable grid bound is not table-specific
def test_column_pairs() -> None:
    from report_rars_column_formal import _choices, stability, summarize

    frame = pd.MultiIndex.from_product(
        [range(4), METHODS, GRID],
        names=["table", "method", "weight"],
    ).to_frame(index=False)
    frame["suite"] = np.where(frame.table < 2, "tabarena", "talent")
    frame["name"] = frame.table
    frame["classes"] = 2+frame.name
    frame["n"] = 3000
    target = 50+30*(1-2*(frame.name % 2))
    err = (frame.weight-target)**2/20000
    signal = frame.method.str.endswith("_injected")
    frame["acc"] = .9-err+.01*signal
    frame["logloss"] = .1+err-.02*signal
    frame["auc"] = .85-err+.005*signal
    frame["matrix"], frame["full"] = 200, 1000
    weights = {m: 30 if m.endswith("_plain") else 50 for m in METHODS}
    result = summarize(frame, weights)
    paired = result["paired"].query('comparison == "write_w0"')
    assert len(paired) == 16 and (paired.w0 == paired.w1).all() and (paired.w0 == 30).all()
    assert (paired.wins == paired.tables).all()
    assert np.allclose(paired.gain, paired.metric.map(dict(acc=1., auc=.005, logloss=.02)))
    assert np.allclose(result["summary"].saving, 80)
    assert (result["oracle"].query('metric == "acc"').weight == 50).all()
    assert len(_choices(frame, weights)) == 5*4*len(METHODS)
    draws = pd.concat([frame.assign(trial=j, split="r0f0") for j in (17, 71, 209)])
    by_seed = stability(draws, weights)
    assert set(by_seed.loc[by_seed.facet.eq("split"), "suite"]) == {"tabarena"}
    assert set(by_seed.loc[by_seed.facet.eq("trial"), "part"]) == {17, 71, 209}
    with pytest.raises(ValueError):
        summarize(frame.iloc[1:], weights)
