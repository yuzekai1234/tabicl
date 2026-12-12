"""Compare grouped exclusion with per-key rebuilding and explicit self-deletion."""

from pathlib import Path

import pytest
import torch

from tabicl._model._anchor_calibration import _center
from tabicl._model._anchor_equality import equality_group
from tabicl._model._anchor_posterior import OmittedPrior


# ---- Hold the candidate ordering fixed, count each remaining key only once
@pytest.mark.parametrize("c", [2, 4])
def test_address_lookup(monkeypatch, c):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _selective_tied_scores import _lookup, _vote, alternatives, shared_terms

    gen = torch.Generator().manual_seed(33)
    u = torch.randn(310, 3, generator=gen)
    labels = torch.randint(c, (len(u),), generator=gen)
    x = torch.cat((u[:2].repeat(2, 1), u.new_full((3, 3), -1.), u.new_full((1, 3), 2.)))
    y = torch.arange(len(x)) // 2 % c
    prior = OmittedPrior.fit(u, labels, c, 32, "none", steps=0, anchors=(x, y), leave_one_out=True)
    query = torch.cat((x[:5], u[2:4], u.new_zeros(1, 3)))
    target = torch.cat((x, query))
    index = prior.index
    own = _lookup(index, target)
    assert int(own[-1]) == -1 and own[4] == own[5]
    remaining = torch.zeros_like(index.tied.full)
    remaining.index_add_(0, index.tied.inverse[:len(u)], torch.nn.functional.one_hot(labels, c).float())
    fast = shared_terms(index, target, y)
    for i, row in enumerate(target):
        exact = torch.bincount(labels[(u == row).all(1)], minlength=c).float()
        assert torch.equal(fast["exact1"][i], equality_group(exact[None], "label")[0, :, 0])
    # Force a known ordering that includes every checked key, even in an approximate index.
    ordered = torch.arange(len(index.tied.full)).expand(len(own), -1).clone()
    for i, address in enumerate(own.tolist()):
        if address >= 0:
            ordered[i, 0], ordered[i, address] = address, 0
    pool = _vote(index.tied.full, remaining, own, ordered[:, :65])
    for i, address in enumerate(own.tolist()):
        votes = []
        for key in ordered[i, :65].tolist():
            if key != address:
                votes.append(index.tied.full[key])
            elif remaining[key].sum():
                votes.append(remaining[key] / remaining[key].sum())
        for j, r in enumerate((1, 4, 16, 64)):
            torch.testing.assert_close(pool[i, :, j], _center((torch.stack(votes[:r]).sum(0) + 1. / c).log()))
    results = dict(alternatives(prior, target))
    torch.testing.assert_close(results["original"], prior.read(target, len(y)), atol=0, rtol=0)
    for a, b in ((0, 2), (1, 3), (4, 6), (0, 8), (4, 12)):
        torch.testing.assert_close(results["shared"][a], results["shared"][b], atol=1e-5, rtol=0)
