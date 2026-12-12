"""Trace frequency memory to its real disjoint rows and explicit prefix counts."""

import pytest
import torch

from tabicl._model._anchor_frequency import FrequencyMemory, input_group


@pytest.mark.parametrize("classes", [2, 4])
@pytest.mark.parametrize("d", [1, 3, 9])
def test_class_counts_and_partial_batches(classes, d):
    torch.manual_seed(337)
    x = torch.randint(7, (302, d)).float()
    bank, query = x[:271], x[271:]
    y = torch.arange(len(bank)) % classes
    index = FrequencyMemory.fit(bank, y, classes, 17, heads=6, bins=5, depth=4)
    signal = index.retrieve(query)
    assert signal.shape == (len(query), classes, min(d, 4))
    torch.testing.assert_close(signal[[3, 7]], index.retrieve(query[[3, 7]]))
    row = query[0]
    # Slow direct matching, with no flattened lookup address.
    result = torch.zeros(classes, min(d, 4))
    for head in range(6):
        mask = torch.ones(len(bank), dtype=torch.bool)
        for j, (col, cuts) in enumerate(zip(index.axes[:, head], index.cuts[:, head])):
            group = (bank[:, col, None] > cuts).sum(1)
            mask &= group == (row[col] > cuts).sum()
            posterior = torch.bincount(y[mask], minlength=classes) + 4 * index.prior
            lift = posterior.log() - index.prior.log()
            result[:, j] += (lift - lift.mean()) / 6
    torch.testing.assert_close(result, signal[0])
    raw = input_group(signal, 14, 3)
    assert raw.shape == (1, len(query), 1 if classes == 2 else classes, 3)
    torch.testing.assert_close(raw[:, :19], input_group(signal[:19], 14, 3))
    assert torch.isfinite(input_group(signal, 7, 1)).all()


def test_preserves_membership_after_label_shuffle_and_class_permutation():
    torch.manual_seed(27)
    x = torch.randn(768, 12)
    x[:, 0] = torch.arange(768) % 3
    y = x[:, 0].long()
    index = FrequencyMemory.fit(x, y, 3, 84)
    shuffled = FrequencyMemory.fit(x, y, 3, 84, shuffle=True)
    assert (index.axes[0] == 0).sum() > 20
    assert torch.equal(index.axes, shuffled.axes) and torch.equal(index.cuts, shuffled.cuts)
    assert not torch.allclose(index.retrieve(x[:8]), shuffled.retrieve(x[:8]))
    perm = torch.tensor([1, 2, 0])
    relabeled = FrequencyMemory.fit(x, perm[y], 3, 84)
    torch.testing.assert_close(index.retrieve(x[:10]), relabeled.retrieve(x[:10])[:, perm])
    with pytest.raises(ValueError, match="budget"):
        FrequencyMemory.fit(x, y, 3, 84, bins=1024)
    with pytest.raises(ValueError, match="lookup"):
        index.retrieve(x[:, 1:])


def test_support_flat_and_absent_classes_are_finite():
    x = torch.zeros(98, 7)
    mem = FrequencyMemory.fit(x, torch.ones(len(x)), 3, 93, guided=False)
    z = mem.retrieve(torch.stack((x[0], x[1] + 1, x[2] - 1)))
    assert torch.isfinite(z).all()
    torch.testing.assert_close(z[1], torch.zeros_like(z[1]))
    torch.testing.assert_close(z[0], z[2])
