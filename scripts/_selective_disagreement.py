"""Can independently calibrated disagreements add information beyond one posterior?

For study_selective_disagreement.py. The primary channel is a C-vector S.
Project extra coordinates off S on active rows, write through a separate
ridge inverse and remove the component in the span of S's read matrix.
The preexisting linear score at every row is then unchanged up to rounding.
This does not constrain the nonlinear classifier that follows.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import Tensor

from tabicl._model._anchor_posterior import Pullback


# ---- Split the score into named groups of evidence
def family_signals(design: Tensor, names: tuple[str, ...], weights: Tensor) -> Tensor:
    """Return C x 5 contributions that sum to the original shallow predictions."""
    if design.ndim != 3 or design.size(2) != len(names) or weights.shape != (len(names),):
        raise ValueError("Mismatched evidence dimensions")
    categories = ("deep", "pool", "pair", "exact", "tree")
    membership = torch.tensor(
        [[float(key.startswith(prefix)) for prefix in categories] for key in names], device=weights.device,
    )
    if not (membership.sum(1) == 1).all():
        raise ValueError("Unknown evidence family")
    return design @ (weights[:, None] * membership)


@torch.no_grad()
def _extra(
    h: Tensor, scores: Tensor, channels: Tensor, active: int, primary: Pullback, reference: Tensor,
) -> Tensor:
    if not 0 < active <= len(h) or len(scores) != len(h) or len(channels) != len(h):
        raise ValueError("Missing active prefix")
    n = active
    x, z = scores - scores[:n].mean(0), channels - channels[:n].mean(0)
    # The centered class space is rank deficient. Use a tiny ridge rather than
    # fitting full-rank class coordinates, for any rare or absent classes.
    gram = x[:n].T @ x[:n]
    gram.diagonal().add_(gram.diagonal().mean().clamp_min(1e-4) * 1e-4)
    beta = torch.linalg.solve_ex(gram, x[:n].T @ z[:n]).result
    z = z - x @ beta
    projection = Pullback.fit(h[:n], z[:n])
    dx = projection.message(h, z)
    # The final singular direction is normally the null class direction.
    u, s, _ = torch.linalg.svd(primary.read, full_matrices=False)
    u = u * (s > 1e-5 * s[0])
    dx = dx - (dx @ u) @ u.T
    # Match displacement energy on the active rows only. Do not use any
    # query norm for this estimate. Bound the scale on degenerate inputs.
    ratio = reference[:n].norm() / dx[:n].norm().clamp_min(1e-6)
    return dx * ratio.clamp_max(4.)


RULES = (
    "base", "gain", "family", "small", "large", "shuffle", "reverse", "isolate",
    "scale", "confidence", "probability", "joint",
)


@torch.no_grad()
def writes(
    h: Tensor, scores: Tensor, parts: Tensor, terms: Tensor, active: int, seed: int,
) -> Iterator[tuple[str, Tensor]]:
    """Generate controlled pre-ICL writes with the K IDs and output mixture held fixed."""
    n = active
    first = Pullback.fit(h[:n], scores[:n])
    reference = first.message(h, scores) * .5
    yield "base", reference
    yield "gain", 1.5 * reference
    coord = parts.flatten(1)
    family = _extra(h, scores, coord, n, first, reference)
    yield "family", reference + .5 * family
    yield "small", reference + .25 * family
    yield "large", reference + family
    gen = torch.Generator(device=h.device).manual_seed(seed + 7408)
    perm = torch.randperm(n, generator=gen, device=h.device)
    yield "shuffle", reference + .5 * torch.cat((family[perm], family[n:]))
    yield "reverse", reference - .5 * family
    yield "isolate", family
    p = scores.softmax(1)
    entropy = -(p * scores.log_softmax(1)).sum(1, keepdim=True)
    # Preserve disagreement within each multiscale family, or use only S.
    for key, value in (("scale", terms.flatten(1)), ("confidence", entropy), ("probability", p)):
        yield key, reference + .5 * _extra(h, scores, value, n, first, reference)
    combo = torch.cat((scores, coord), dim=1)
    yield "joint", .5 * Pullback.fit(h[:n], combo[:n]).message(h, combo)
