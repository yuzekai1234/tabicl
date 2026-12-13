"""A800: python -m pytest tests/test_selective_rulebook.py."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import _selective_rulebook as book


# ---- Exact support checks using artificial low-cardinality schemas
def _sample(device: str = "cpu") -> tuple:
    rng = torch.Generator().manual_seed(1835)
    x = torch.randint(3, (4096, 10), generator=rng)
    y = ((x[:, :3] == 1).all(1) | ((x[:, 5:8] == 0).all(1) & x[:, 8].eq(2))).long()
    return x.float().to(device), y.float().to(device)


def test_merge_distinct_rules_and_scores() -> None:
    candidates = torch.tensor([[0, 12, 159], [12, 159, 0], [99, 61, 2], [1, 4, 7]])
    chosen = book._retain(candidates, torch.tensor([.5, 5., 3., -torch.inf]), 50)
    torch.testing.assert_close(chosen, torch.tensor([[0, 12, 159], [2, 61, 99]]))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA only"))])
def test_fold_blind_addresses_have_expected_support(device: str) -> None:
    x, y = _sample(device)
    rules = book.RuleBook.fit(x, y, 2, 7)
    assert rules.width == 9 and all(t.device.type == device for t in rules.tensors())
    found = False
    for depth, patterns, lifts in zip(book.DEPTH, rules.patterns, rules.contrasts):
        assert depth == patterns.shape[1] and 0 < len(patterns) <= book.RETAIN
        assert len(patterns.unique(dim=0)) == len(patterns)
        assert (patterns[:, 1:] // 3 > patterns[:, :-1] // 3).all()
        p = patterns[0]
        hit = (x[:, p // 3] == (p % 3)).all(1)
        count = torch.bincount(y[hit].long(), minlength=2)
        weight = ((count + 8. * rules.prior) / (len(y[hit]) + 8.) / rules.prior).log()
        torch.testing.assert_close(lifts[0], weight - weight.mean())
        if depth == 3:
            found = ((patterns == patterns.new_tensor([1, 4, 7])).all(1)).any().item()
    assert found
    target = x[:23].clone()
    target[2] = -11.
    scores = rules.read(target)
    torch.testing.assert_close(scores[2], torch.zeros_like(scores[2]))
    torch.testing.assert_close(scores, torch.cat([rules.read(t) for t in target.split(7)]))
    mixed = book.UnionRules(rules, None, scores)
    assert mixed.training(torch.tensor([1], device=device)) is scores
    torch.testing.assert_close(mixed.read(target), scores)
    assert mixed.tensors()[0] is rules.columns


def test_empty_group_shuffle_unknowns():
    x, y = _sample()
    baseline = book.RuleBook.fit(x, y, 2, 9)
    shuffled = book.RuleBook.fit(x, y, 2, 9, shuffle=True)
    torch.testing.assert_close(baseline.prior, shuffled.prior)
    assert not torch.equal(baseline.read(x[:16]), shuffled.read(x[:16]))
    assert book.RuleBook.fit(x[:, :2], y, 2, 9).read(x[:2, :2]).shape == (2, 2, 0)
    assert baseline.read(x[:0]).shape == (0, 2, 9)
    with pytest.raises(ValueError):
        book.RuleBook.fit(x, y[:1], 2, 7)
