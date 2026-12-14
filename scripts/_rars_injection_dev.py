"""Internal matched experiments for the augmented inverse. Not a production ensemble."""

from __future__ import annotations

from collections.abc import Iterator

from torch import Tensor

from _rars_unified import EvidenceField, inject


def screen(h: Tensor, field: EvidenceField) -> Iterator[tuple[str, Tensor]]:
    """Compare stationary formulations. No settings are chosen per dataset."""
    for lam in (1, 2, 4, 8, 16):
        d = inject(h, field, lam=lam)
        yield f"aug{lam}", d
        if lam in (2, 4, 8):
            yield f"light{lam}", .75 * d
            yield f"strong{lam}", 1.5 * d
            yield f"high{lam}", 2. * d
    for removal in ("native", "new", "residual", "both", "negate"):
        yield "without_" + removal, inject(h, field, ablate=removal)
    # Same frame family, no performance-based choice of coordinate convention.
    for seed in (317, 821, 9607):
        yield f"seed{seed}", inject(h, field, seed=seed)
