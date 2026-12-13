"""A800: python -m pytest tests/test_selective_coverage.py."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import _selective_coverage as cov
from _selective_calibrated import _KeyPrior
from _selective_omitted_reader import _posterior
from study_selective_coverage import RULES


@pytest.mark.parametrize("n", [2048, 2053, 3133, 25000])
def test_nested_priority_and_preserved_class_mass(n: int):
    y = torch.arange(n) % 5
    y[-9:] = 5
    prior = torch.bincount(y)
    left = dict((k, (ids, labels)) for k, ids, labels in cov._sources(y, 811))
    right = dict((k, (ids, labels)) for k, ids, labels in cov._sources(y, 811))
    assert tuple(left) == (*cov.FRACTIONS, "null")
    last = torch.tensor([], dtype=torch.long)
    for name, den in cov.FRACTIONS.items():
        ids, labels = left[name]
        assert torch.equal(ids, right[name][0]) and torch.equal(y[ids], labels)
        assert torch.isin(last, ids).all() and (ids[1:] > ids[:-1]).all()
        assert abs(len(ids) - n / den) < 1.
        assert (torch.bincount(labels, minlength=6).sub(prior / den).abs() < 1.).all()
        last = ids
    assert torch.equal(last, torch.arange(n)) and torch.equal(last, left["null"][0])
    assert torch.equal(torch.bincount(left["null"][1]), prior) and not torch.equal(left["null"][1], y)
    assert torch.equal(left["null"][1], right["null"][1])


def test_reference_posteriors_and_calibration_exclusion():
    g = torch.Generator().manual_seed(148)
    source = torch.randint(8, (1039, 7), generator=g).float()
    x, a, q = source[:810], source[810:1015], source[1015:]
    y = torch.randint(4, (len(x),), generator=g).float()
    y[y == 2] = 1
    labels = torch.randint(4, (len(a),), generator=g).float()
    pop = torch.bincount(y.long(), minlength=4)
    reads = cov._read(x, y, pop, 17, a, labels, q, 0)
    refs = dict(
        union=_KeyPrior.compile(x, y, 4, 17, a, labels, 0, moments=True),
        complete=_posterior("complete", x, y, 4, 17, a, labels, 0),
    )
    for name, ref in refs.items():
        torch.testing.assert_close(reads[name].scores, ref.read(torch.cat([a, q]), len(a)))
        torch.testing.assert_close(reads[name].fold_order, ref.order)
    held = reads["complete"].fold_order.tensor_split(2)[0]
    changed = labels.clone()
    changed[held] = (labels[held] + 1) % 4
    hidden = cov._read(x, y, pop, 17, a, changed, q, 0)
    single = cov._read(x, y, pop, 17, a, labels, q[:1], 0)
    for key, msg in reads.items():
        torch.testing.assert_close(msg.scores[held], hidden[key].scores[held])
        torch.testing.assert_close(msg.scores[:len(a) + 1], single[key].scores)
        delta = torch.randn(1, len(a) + len(q), 12, generator=g)
        out = cov._reassign(delta, msg, 17)
        assert not torch.equal(delta, out) and torch.equal(delta[:, len(a):], out[:, len(a):])
        for part in msg.fold_order.tensor_split(2):
            torch.testing.assert_close(out[:, part].sort(1).values, delta[:, part].sort(1).values)


def test_registered_and_invalid_protocol():
    assert len(RULES) == len(set(RULES)) == 32
    with pytest.raises(ValueError):
        next(cov._sources(torch.ones(2000), 0))
