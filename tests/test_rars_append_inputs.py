"""A800. python -m pytest tests/test_rars_append_inputs.py"""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_append_inputs import CATEGORY, COMMON, features, matched
from _rars_unified import EvidenceField


# ---- Sensory controls never use query, opposite-fold or query-label statistics
@pytest.mark.parametrize("classes", [0, 2, 7, 12, 100])
def test_control_inputs(classes: int) -> None:
    torch.manual_seed(771)
    n, k = 137, 89
    z = torch.randn(n, classes * 5 if classes else 33)
    order = torch.randperm(k)
    field = EvidenceField(z, order)
    p = torch.randn(n, classes).softmax(1) if classes else None
    outputs = features(field, p)
    assert tuple(outputs) == (CATEGORY if classes else COMMON)
    assert outputs["forecast"].shape == (n, max(1, classes-1))
    assert outputs["field"].shape == (n, (z.size(1)+2)//3, 3)
    assert torch.count_nonzero(outputs["empty_field"]) == 0
    assert torch.count_nonzero(outputs["empty_forecast"]) == 0
    assert torch.count_nonzero(outputs["field"].flatten(1)[:, z.size(1):]) == 0
    truncated = features(EvidenceField(z[:-4], order), p[:-4] if classes else None)
    first, second = order.tensor_split(2)
    changed = z.clone()
    changed[second] += 100.
    prob = p.clone() if classes else None
    if classes:
        prob[second] = 1./classes
    perturbed = features(EvidenceField(changed, order), prob)
    for name, value in outputs.items():
        torch.testing.assert_close(value[:-4], truncated[name])
        torch.testing.assert_close(value[first], perturbed[name][first])
    prices = {name: value.numel() for name, value in outputs.items()}
    matched(prices)
    with pytest.raises(ValueError):
        matched(dict(prices, empty_field=0))


def test_control_constant_channels() -> None:
    z = torch.ones(28, 33)
    outputs = features(EvidenceField(z, torch.randperm(7)))
    assert all(not v.abs().any() for v in outputs.values())
    with pytest.raises(ValueError):
        features(EvidenceField(z, torch.randperm(7)), group=4)
