"""Mass conservation, support identities and a weighted-attention control."""

from pathlib import Path

import pytest
import torch

from tabicl._model._anchor_memory import AnchorMoments, assign_omitted
from tabicl._model._selective import read_context
from tabicl._model.tabicl import TabICL


@pytest.mark.parametrize("n,k", [(31, 1), (31, 4), (128, 25), (64, 64)])
def test_votes_preserve_omitted_mass_and_anchor_identity(n, k):
    gen = torch.Generator().manual_seed(64)
    ids = torch.stack([torch.randperm(n, generator=gen)[:k] for _ in range(3)])
    index = torch.randn(3, n, 15, generator=gen)
    index[1] = 1.
    edges = assign_omitted(index, ids, 42, limit=5)
    assert edges.omitted.shape == (3, n - k)
    assert torch.equal(torch.cat((edges.omitted, ids), 1).sort(1).values, torch.arange(n).expand(3, -1))
    assert edges.destinations.numel() <= 2 * (n - k) * 3
    torch.testing.assert_close(edges.weights.sum(2), torch.ones(3, n - k))
    if k > 1:
        assert (edges.destinations.sort(2).values.diff(dim=2) != 0).all()
    torch.testing.assert_close(edges.counts().sum(1), torch.full((3,), float(n)))
    torch.testing.assert_close(edges.reduce(index).sum(1), index.gather(
        1, edges.omitted.unsqueeze(-1).expand(-1, -1, 15)
    ).sum(1), atol=5e-5, rtol=1e-5)
    keys = torch.randn(3, n, 8, generator=gen)
    y = torch.randint(0, 3, (3, n), generator=gen)
    values = torch.eye(8)[y]
    info = AnchorMoments.build(keys, y, values, ids, edges, 3)
    torch.testing.assert_close(info.counts, edges.shuffle(98).counts())
    target = (keys + values).sum(1)
    torch.testing.assert_close((info.blend(1., 1.) * info.counts[..., None]).sum(1), target, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(info.active, (keys + values).gather(1, ids[..., None].expand(-1, -1, 8)))
    if k == n:
        assert torch.equal(info.blend(.7, .5), info.active)


def test_bad_shape_or_candidate_configuration():
    with pytest.raises(ValueError):
        assign_omitted(torch.zeros(2, 4, 1), torch.zeros(2, 1, dtype=torch.long), 0, fanout=4, width=2)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_log_mass_matches_repetition_without_length_scaling(monkeypatch, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from study_selective_moments import weighted_logits

    torch.manual_seed(17)
    head = TabICL(
        max_classes=3, embed_dim=16, col_num_blocks=2, col_nhead=2, col_num_inds=8, row_num_blocks=2,
        row_nhead=2, row_num_cls=2, icl_num_blocks=2, icl_nhead=2, icl_ssmax=False,
    ).eval().icl_predictor.to(device)
    for block in head.tf_icl.blocks:
        torch.nn.init.xavier_normal_(block.attn.out_proj.weight)
    a, q = torch.randn(1, 3, 32, device=device), torch.randn(1, 8, 32, device=device)
    counts = torch.tensor([[1., 3., 2.]], device=device)
    with torch.autocast(device, enabled=device == "cuda"):
        control = read_context(head, a[:, [0, 1, 1, 1, 2, 2]], q, 3)
        result = weighted_logits(head, a, q, counts, 3)
    tol = .003 if device == "cuda" else 2e-5
    torch.testing.assert_close(result, control, atol=tol, rtol=tol)
