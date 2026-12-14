"""Unit checks for fixed-rank and fixed-mass corrections."""

import torch

from tabicl._model._anchor_innovation import correction_terms, counts


def test_frequencies_and_matched_null():
    y = torch.tensor([1, 0, 1, 2, 2, 0, 1])
    ids = torch.tensor([0, 1, 3, 4])
    near = torch.stack((ids, ids.flip(0)))
    values = counts(y, near, torch.ones_like(y).float(), 3)
    torch.testing.assert_close(values[-1], torch.tensor([[1., 1., 2.]]).expand(2, 3))
    tests = correction_terms(torch.randn(2, 3), y, ids, ids, near, near)
    for size in (1, 4, 16, 64):
        for tag in ("match", "error", "mass"):
            torch.testing.assert_close(tests[f"{tag}{size}"], torch.zeros(2, 3))


def test_unseen_fold_does_not_change_estimate():
    torch.manual_seed(311)
    y = torch.randint(4, (200,))
    visible = torch.arange(150)
    ids = visible[:60]
    q = torch.randn(32, 4)
    a = torch.randint(len(visible), (32, 64))
    b = torch.randint(len(ids), (32, 60))
    terms = correction_terms(q, y, ids, visible, a, b)
    y[150:] = (y[150:] + 1) % 4
    other = correction_terms(q, y, ids, visible, a, b)
    for key in terms:
        torch.testing.assert_close(terms[key], other[key])
        torch.testing.assert_close(terms[key].mean(-1), q.new_zeros(len(q)), atol=1e-6, rtol=0)
