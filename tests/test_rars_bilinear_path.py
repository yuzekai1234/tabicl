"""A800. python -m pytest tests/test_rars_bilinear_path.py"""

from itertools import permutations
from math import sqrt
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_bilinear_path import ARMS, MASKS, PLAYERS, contributions, factors, probe
from _rars_similarity import Model


# ---- Interventions against an explicit dense product on a toy context
@pytest.mark.parametrize("k", [4, 19])
def test_all_sixteen_products(k: int) -> None:
    torch.manual_seed(44)
    n, d = k+6, 8
    model = Model.fit(torch.randn(n, 3), k)
    bank = {t: (torch.randn(1, 2, n, d), torch.randn(1, 2, k, d)) for t in ("off", "old", "neg")}
    v = torch.randn_like(bank["off"][1])
    q, key = bank["off"]
    a, b = (.5*(up-down) for up, down in zip(bank["old"], bank["neg"], strict=True))
    left, right = model.project(a), model.project(b)
    explicit = [x @ y.transpose(-2, -1) for x in (left, a-left) for y in (right, b-right)]
    base = q @ key.transpose(-2, -1)
    for i, arm in enumerate(MASKS):
        delta = sum(x*int(bool((1 << j) & i)) for j, x in enumerate(explicit))
        answer = ((base+delta)/sqrt(d)).softmax(-1) @ v
        torch.testing.assert_close(answer, probe(arm, bank, v, model))
    exact = probe("added", bank, v, model)
    for key in ("padded", "mask15"):
        torch.testing.assert_close(exact, probe(key, bank, v, model))
    with pytest.raises(ValueError):
        factors(a, b, (left, right), 16)


@pytest.mark.parametrize("i", [0, 7, 11])
def test_all_orders(i: int) -> None:
    gen = np.random.default_rng(i)
    y = {arm: float(gen.normal()) for arm in ARMS}
    result = contributions(y)
    total = {p: 0. for p in PLAYERS}
    for order in permutations(range(4)):
        mask = 0
        for key in order:
            new = mask + (1 << key)
            total[PLAYERS[key]] += (y[MASKS[new]]-y[MASKS[mask]])/24.
            mask = new
    for p, z in total.items():
        assert result["share_"+p] == pytest.approx(z)
    assert result["wide_net"] == pytest.approx(sum(total.values()))
    assert result["wide_net"] == pytest.approx(result["uncrossed"] + result["mixed_after_FR"])
    assert result["wide_net"] == pytest.approx(result["added_net"] + result["width_drift"] + result["split_drift"])
