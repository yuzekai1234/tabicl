"""Sparse address transfer invariants."""

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from _selective_address import aggregate


# ---- Each active label must be absent from its own posterior
def test_no_active_self_label_or_query_coupling() -> None:
    target = torch.tensor([[1, 1, 2, 3, 2, 0], [1, 0, 1, 3, 3, 2]])
    other = torch.tensor([[2, 2, 3, 1, 1], [1, 2, 1, 1, 3]])
    y, u = torch.tensor([1, 2, 2, 0]), torch.tensor([0, 1, 1, 0, 1])
    prepared = aggregate(y, u, u.flip(0), target, other, 3, 4, 1.)
    for pos in range(len(y)):
        altered = y.clone()
        altered[pos] = (altered[pos] + 1) % 3
        result = aggregate(altered, u, u.flip(0), target, other, 3, 4, 1.)
        for key, full in vars(prepared).items():
            torch.testing.assert_close(full[pos], getattr(result, key)[pos])
    cropped = aggregate(y, u, u.flip(0), target[:, :-1], other, 3, 4, 1.)
    for key, full in vars(prepared).items():
        torch.testing.assert_close(full.sum(1), torch.ones(len(full)))
        torch.testing.assert_close(full[:-1], getattr(cropped, key))
    # The fourth row is isolated in both codebooks on the K side.
    torch.testing.assert_close(prepared.active[3], torch.full((3,), 1. / 3))


def test_single_tree_histograms() -> None:
    active = torch.tensor([0, 1])
    other = torch.tensor([1, 0, 1])
    query_codes = torch.tensor([[0, 1, 1]])
    other_codes = torch.tensor([[0, 1, 0]])
    result = aggregate(active, other, other, query_codes, other_codes, 2, 2, 2.)
    torch.testing.assert_close(result.joint, torch.tensor([[.25, .75], [2. / 3, 1. / 3], [.5, .5]]))
    torch.testing.assert_close(result.joint, result.shuffled)
