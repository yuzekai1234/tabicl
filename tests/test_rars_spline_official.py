"""On A800: PYTHONPATH=src:.:scripts pytest tests/test_rars_spline_official.py."""

import pytest
import torch

from study_rars_spline_kernel import corrections
from _rars_value_ledger import CHARGES, TREE
from report_rars_spline_official import METHODS, NAMES, _work, charge
from study_rars_spline_official import ANCHORS, ARMS, OPTION, calibrations


@pytest.mark.parametrize("classes", (2, 10, 17))
def test_official_equals_protocol(classes: int) -> None:
    generator = torch.Generator().manual_seed(812)
    k, m, q = 33, 98, 7
    order = torch.randperm(k, generator=generator)
    y, u = torch.arange(k)%classes, torch.arange(m)%classes

    def features(n: int) -> list[torch.Tensor]:
        return [torch.randn(n, classes, d, generator=generator) for d in (4, 3, 5, 9, 2)]

    design = [features(k+q), features(m), features(q)]
    x, z = [torch.randn(n, 5, generator=generator) for n in (k+m, q)]
    data = dict(meta={"c": classes, "seed": 499}, x=x, query=z, ids=torch.arange(k), labels=torch.cat((y, u)),
                views=[{"neural": 112}])
    previous, _ = corrections(data, y, u, order, design)
    meter = {}
    old, new, sources = calibrations(x, data["labels"], z, data["ids"], u, order, design, meter, 499, classes)
    assert len(sources) == 5 and meter["extra"]["matmul"] > 0
    for name, read in (("old", old), (OPTION, new)):
        assert torch.equal(read.logits, previous[name].logits)
        assert torch.equal(read.parts, previous[name].parts)
    altered = [*design[:2], features(q)]
    _, change, _ = calibrations(x, data["labels"], -z, data["ids"], u, order, altered, {}, 499, classes)
    assert torch.equal(new.logits[:k], change.logits[:k]) and torch.equal(new.parts[:k], change.parts[:k])
    assert not torch.equal(new.logits[k:], change.logits[k:])


def test_budget_control_bills() -> None:
    old = dict.fromkeys(CHARGES, 0)
    for k in ("boost", "extra"):
        old.update({k+"_"+name: 5 for name in TREE})
    old.update(matmul=13, proposed=113, neural=100, selection=2, write=3, late=110, read=8)
    base = dict(old)
    extra = dict(work=dict(local=dict(matmul=1, solve=5), columns=dict(matmul=2)))
    changed = charge(old, [extra]*5, dict(matmul=1, solve=9))
    assert old == base
    assert changed["proposed"] == 129 and changed["extended"] == 163 and changed["read"] == 24
    assert changed["shared"] == 129 and changed["repeated"] == 0
    costs = _work(old, changed)
    assert costs["baseline_flops"] == 113
    assert costs["proposed_flops"] == 129 and costs["output_flops"] == 129
    assert costs["late80_flops"] == 126
    assert costs["proposed70_flops"]-costs["late70_flops"] == costs["write_flops"]-costs["baseline_late_flops"]
    with pytest.raises(ValueError):
        charge(old, [extra]*2, dict(matmul=1))


def test_distinct_canonical_endpoints() -> None:
    assert len(ANCHORS) == 10 and len(set(ARMS)) == len(ARMS) == len(set(NAMES.values())) == 24
    assert len(METHODS) == len(set(METHODS)) == 27
    assert NAMES["60/spline/spline"] == "proposed" and NAMES["60/spline/off"] == "late"
    assert ANCHORS["60/old/old"] == "proposed" and ANCHORS["70/old/off"] == "late70"
