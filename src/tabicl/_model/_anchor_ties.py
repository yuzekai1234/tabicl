"""Average votes within exact feature ties while retaining active-set membership.

Repeated features are exchangeable for a metric lookup. If a tied run
straddles a rank cutoff the top-k operation may select arbitrary labels.
Average over this choice analytically, before producing class log odds.
No labels enter the equality test, including labels of selected rows.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from ._anchor_calibration import _basis
from ._anchor_equality import EqualRows


# ---- Counts of (label, active) conditional on the address
@dataclass
class TiedRows:
    """One support key per distinct feature vector with its class histogram."""

    representative: Tensor
    inverse: Tensor
    full: Tensor
    active: Tensor
    mass: Tensor

    @classmethod
    @torch.no_grad()
    def build(
        cls,
        x: Tensor,
        y: Tensor,
        classes: int,
        active: Tensor,
        seed: int,
    ) -> TiedRows:
        """Fit all sufficient statistics on the supplied (possibly probe-free) bank."""
        if active.shape != (len(x),) or active.dtype != torch.bool:
            raise ValueError("Expected one active flag per bank row")
        bank = EqualRows.build(x, y, classes, seed)
        return cls.from_index(bank, y, classes, active)

    @classmethod
    @torch.no_grad()
    def from_index(cls, bank: EqualRows, y: Tensor, classes: int, active: Tensor) -> TiedRows:
        """Share the verified equality dictionary with exact-match lookups."""
        if (len(bank.x) != len(y) or y.shape != active.shape or active.dtype != torch.bool
                or bank.prefix.size(1) != classes):
            raise ValueError("Incompatible equality index or active flags")
        start = F.pad(bank.codes[1:] != bank.codes[:-1], (1, 0), value=True)
        group = start.long().cumsum(0) - 1
        # Keep unique banks in their original order, even under tied distances.
        representative, order = bank.order[start].sort()
        inverse = torch.empty_like(bank.order)
        inverse[bank.order] = order.argsort()[group]
        freq = F.one_hot(y.long(), classes).float()
        shape = len(representative), classes
        total = freq.new_zeros(shape).index_add_(0, inverse, freq)
        kept = freq.new_zeros(shape).index_add_(0, inverse, freq * active[:, None])
        mass = total.sum(1)
        return cls(representative, inverse, total / mass[:, None], kept / mass[:, None], mass)

    @torch.no_grad()
    def terms(
        self,
        logits: Tensor,
        neighbors: Tensor,
        mode: str = "marginal",
        scales: tuple[int, ...] = (1, 4, 16, 64),
    ) -> dict[str, Tensor]:
        """Return multiscale full and active votes at either row or distinct-key ranks.

        With 'marginal' the neighbor indices are local bank row IDs from the
        original search. With 'expand' or 'unique' they are ranks in the
        representative bank. 'expand' consumes a run's original multiplicity,
        while 'unique' gives all unique keys equal weight.
        """
        if (mode not in ("marginal", "expand", "unique") or neighbors.ndim != 2 or len(logits) != len(neighbors)
                or logits.size(1) != self.full.size(1) or not scales or min(scales) < 1 or not neighbors.size(1)):
            raise ValueError("Invalid tied neighborhood")
        groups = self.inverse[neighbors] if mode == "marginal" else neighbors
        blocks = {}
        # Chunk to avoid keeping a Q by 64 by C tensor for native workloads.
        for part, score in zip(groups.split(8192), logits.split(8192)):
            full, kept = self.full[part], self.active[part]
            if mode == "expand":
                mass = self.mass[part]
                before = mass.cumsum(1) - mass
            for scale in scales:
                if mode == "expand":
                    amount = torch.minimum((scale - before).clamp_min(0.), mass)
                    tally = (full * amount[..., None]).sum(1)
                    active = (kept * amount[..., None]).sum(1)
                else:
                    tally = full[:, :scale].sum(1)
                    active = kept[:, :scale].sum(1)
                for key, value in _basis(score, tally, active, scale).items():
                    blocks.setdefault(key, []).append(value)
        return {key: torch.cat(values) for key, values in blocks.items()}

    def tensors(self) -> list[Tensor]:
        """List resident statistics for resource accounting."""
        return list(vars(self).values())
