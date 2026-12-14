"""On A800: PYTHONPATH=src:.:scripts pytest tests/test_rars_paired_official.py."""

import pytest
import torch

import _rars_rei_recipe as recipe
from _rars_paired_refit import candidates
from _rars_value_ledger import CHARGES, TREE
from report_rars_paired_official import METHODS, NAMES, _work, charge
from study_rars_paired_observations import location
from study_rars_paired_official import ANCHORS, ARMS, calibrations


@pytest.mark.parametrize("classes", (2, 10, 17))
def test_official_equals_protocol(classes: int) -> None:
    generator = torch.Generator().manual_seed(812)
    k, m, q = 33, 98, 7
    order = torch.randperm(k, generator=generator)
    y, u = torch.arange(k)%classes, torch.arange(m)%classes

    def features(n: int) -> list[torch.Tensor]:
        return [torch.randn(n, classes, d, generator=generator) for d in (4, 3, 5, 7, 2)]

    design = [features(k+q), features(m), features(q)]
    expansion = features(m)
    stored = recipe.calibrate(y, u, order, design)
    previous = dict(candidates(y, u, order, design, expansion, stored, {}))
    meter = {}
    old, new = calibrations(y, u, order, design, expansion, meter)
    assert 0 < meter["extra"]["matmul"] < meter["base"]["matmul"]
    for name, read in (("old", old), ("paired", new)):
        assert torch.equal(read.logits, previous[name].logits)
        assert torch.equal(read.parts, previous[name].parts)
    shadow, change = calibrations(y, u, order, design, features(m), {})
    assert torch.equal(old.parts, shadow.parts)
    assert torch.equal(new.logits[:k], change.logits[:k]) and torch.equal(new.parts[:k], change.parts[:k])
    assert not torch.equal(new.logits[k:], change.logits[k:])


def test_budget_control_bills() -> None:
    old = dict.fromkeys(CHARGES, 0)
    for k in ("boost", "extra"):
        old.update({k+"_"+name: 5 for name in TREE})
    old.update(matmul=13, proposed=113, neural=100, selection=2, write=3, late=110, read=8)
    base = dict(old)
    extra = dict(work={"all": dict(matmul=3, solve=5),
                       "trees": {k: dict.fromkeys(TREE, 1) for k in ("boost", "extra")}})
    changed = charge(old, [extra]*3, dict(matmul=1, solve=9))
    assert old == base
    assert changed["proposed"] == 123 and changed["extended"] == 147 and changed["read"] == 18
    costs = _work(old, changed)
    assert costs["baseline_flops"] == 113
    assert costs["proposed_flops"] == 123 and costs["both_flops"] == 123
    assert costs["late80_flops"] == 120
    assert costs["proposed70_flops"]-costs["late70_flops"] == costs["write_flops"]-costs["baseline_late_flops"]
    with pytest.raises(ValueError):
        charge(old, [extra]*2, dict(matmul=1))


def test_distinct_files_and_canonical_endpoints() -> None:
    assert len({location(i, j, k) for i in range(1340) for j in range(3) for k in range(3)}) == 12060
    with pytest.raises(ValueError):
        location(-1, 0, 0)
    assert len(ANCHORS) == 10 and len(set(ARMS)) == len(ARMS) == len(set(NAMES.values())) == 24
    assert len(METHODS) == len(set(METHODS)) == 27
    assert NAMES["60/paired/old"] == "proposed" and NAMES["60/paired/off"] == "late"
    assert ANCHORS["60/old/old"] == "proposed" and ANCHORS["70/old/off"] == "late70"
