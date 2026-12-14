"""Check that only sample identities change in candidate experiments."""

from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize("k", [3, 97, 250])
def test_candidate_rules_keep_every_quota(monkeypatch, k):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from study_selective_reserve import RULES, _selections

    g = torch.Generator().manual_seed(60)
    y = torch.randint(4, (321,), generator=g)
    y[:2] = 4
    scores = torch.randn(len(y), 6, generator=g)
    results = _selections(y, scores, k, 200, .4)
    assert set(results) == set(RULES)
    permuted = _selections(5 - y, scores.flip(1), k, 200, .4)
    repeated = _selections(y, scores, k, 200, .4)
    for name, selected in results.items():
        assert len(selected.unique()) == k
        torch.testing.assert_close(torch.bincount(y[selected], minlength=6), torch.bincount(y[:k], minlength=6))
        torch.testing.assert_close(selected, repeated[name])
        # The two systematic rules draw a different random phase per class.
        if name not in ("spread", "ordered"):
            torch.testing.assert_close(selected, permuted[name])
    with pytest.raises(ValueError):
        _selections(y, scores, k, 200, 0.)
