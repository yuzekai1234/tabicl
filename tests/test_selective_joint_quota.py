"""Check optimal integer allocations, minimal ID edits and label permutation symmetry."""

import itertools
from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize("budget", [3, 5, 9, 11, 14])
def test_joint_quota_optimal(monkeypatch, budget):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _selective_joint_quota import SETTINGS, joint_rows

    counts = [2, 5, 7]
    y = torch.repeat_interleave(torch.arange(3), torch.tensor(counts))
    ids = torch.randperm(len(y), generator=torch.Generator().manual_seed(71))[:budget]
    candidates = [
        q for q in itertools.product(*(range(1, m + 1) for m in counts)) if sum(q) == budget
    ]
    for power, beta in SETTINGS.values():
        def objective(q):
            return sum(m**power * (1 / (j + 1) + beta / (m - j + 1)) for m, j in zip(counts, q))

        rows = joint_rows(y, ids, 3, 47, power, beta)
        quota = torch.bincount(y[rows], minlength=3)
        assert len(rows.unique()) == len(ids) and quota.min() >= 1
        assert objective(quota.tolist()) == pytest.approx(min(map(objective, candidates)))
        possible = torch.minimum(torch.bincount(y[ids], minlength=3), quota).sum()
        assert torch.isin(rows, ids).sum() == possible
        alternative = joint_rows((y + 2) % 3, ids, 3, 47, power, beta)
        assert torch.equal(rows, alternative)


def test_joint_quota_unobserved_class(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _selective_joint_quota import joint_rows

    y = torch.tensor([0, 0, 0, 0, 0, 2, 2, 2])
    ids = torch.tensor([0, 1, 2, 6])
    assert joint_rows(y, ids, 3, 0, 1., 1.).numel() == 4
    with pytest.raises(ValueError, match="budget"):
        joint_rows(y, ids[:2], 3, 0, 1., 1.)
