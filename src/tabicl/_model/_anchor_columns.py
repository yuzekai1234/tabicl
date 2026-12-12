"""Retrieve omitted-row evidence before the feature and row transformers.

An omitted-only bank serves the same evidence function for every K support
and every production query. It receives neither an active label nor a
production label. The K real labels let the frozen encoder and ICL infer
which retrieved features to trust. Rank windows use sorted indices. The
exact neighbor control streams bounded score tiles, but still has O(MK)
distance work for M omitted rows. A separate hash mode bounds candidates.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from ._anchor_calibration import _rank_terms
from ._anchor_memory import _candidates
from ._axis_regions import column_scale_gain
from ._metric import MetricMemory
from ._routed_search import nearest_keys, score_cells


# ---- Bounded-candidate local votes
def _hashed(
    z: Tensor, query: Tensor, precision: Tensor, seed: int, size: int, rounds: int = 8, width: int = 32,
) -> Tensor:
    """One score per distinct candidate, without a query-dependent tie break."""
    generator = torch.Generator(device=z.device).manual_seed(seed)
    bits = 16
    planes = torch.randn(z.size(1), bits * rounds, device=z.device, generator=generator)
    planes = planes * precision.sqrt()[:, None]
    power = torch.arange(bits, device=z.device, dtype=torch.float32).exp2()

    def code(x: Tensor) -> Tensor:
        values = ((x @ planes) > 0).float().view(len(x), rounds, bits)
        return (values @ power).T[None].contiguous()

    data = code(z)
    # Resolve collisions once on the bank. All queries use the same midpoint.
    noise = torch.rand(data.shape, device=z.device, generator=generator)
    table, order = (data + noise).sort(-1)
    k = min(size, width, len(z))
    out = []
    tile = max(1, (1 << 24) // (width * rounds * z.size(1)))
    for block in query.split(tile):
        candidates = _candidates(table, order, code(block) + .5, width)[0].sort(1).values
        duplicate = F.pad(candidates[:, 1:] == candidates[:, :-1], (1, 0))
        scores = ((z[candidates] - block[:, None]).square() * precision).sum(2)
        scores.masked_fill_(duplicate, torch.inf)
        out.append(candidates.gather(1, scores.topk(k, largest=False).indices))
    return torch.cat(out)


def _votes(neighbors: Tensor, y: Tensor, classes: int) -> Tensor:
    """Use a fixed pseudo-count, returning centered class log probabilities."""
    tally = torch.zeros(len(neighbors), classes, device=y.device)
    rank = torch.arange(1, neighbors.size(1) + 1, device=y.device).float()
    votes = rank.reciprocal().expand_as(neighbors)
    tally.scatter_add_(1, y[neighbors].long(), votes)
    logits = (tally + .5 / classes).log()
    return logits - logits.mean(1, keepdim=True)


def append_evidence(x: Tensor, k: int, evidence: tuple[Tensor, ...]) -> Tensor:
    """Scale the new columns on K visible rows only. For binary labels one log-odds suffices."""
    if not 0 < k <= len(x) or not evidence or any(len(item) != len(x) for item in evidence):
        raise ValueError("Expected at least one support row and a matching evidence matrix")
    col = torch.cat([a[:, 1:] if a.size(1) == 2 else a for a in evidence], dim=1)
    std, mean = torch.std_mean(col[:k], dim=0, correction=0)
    return torch.cat((x, ((col - mean) / std.clamp_min(1e-4)).clamp(-6, 6)), 1)


# ---- Retrieval keyed by omitted features and labels alone
@dataclass
class OmittedBank:
    """The feature bank is fitted without using any labels from active supports."""

    x: Tensor
    metric: MetricMemory
    column: int | None
    seed: int

    @classmethod
    @torch.no_grad()
    def fit(
        cls, x: Tensor, y: Tensor, classes: int, seed: int, adapt: int = 16, axis: bool = True,
    ) -> OmittedBank:
        """Fit a diagonal metric and optionally choose one locally informative axis."""
        metric = MetricMemory.fit(x, y, classes, seed, adapt)
        col = None
        if axis:
            _, gain = column_scale_gain(x, y, classes, seed)
            col = int(gain.argmax())
        return cls(x, metric, col, seed)

    @torch.no_grad()
    def neighbors(self, query: Tensor, method: str, size: int = 32) -> Tensor:
        """Use a bounded hash lookup or an exact, tiled upper-cost control."""
        bank = self.metric
        z = ((query.float() - bank.mean) / bank.scale).clamp(-6, 6)
        if method == "hash":
            return _hashed(bank.bank, z, bank.precision, self.seed, size)
        if method == "exact":
            # Never form the full score matrix, even on smaller tables.
            cells = min(score_cells(z), len(bank.bank) * max(1, len(z) // 2))
            return nearest_keys(bank.bank, z, size, cells, precision=bank.precision)
        raise ValueError("Unknown retrieval mode")

    @torch.no_grad()
    def features(
        self, query: Tensor, neighbors: Tensor | None, shuffle: bool = False,
    ) -> dict[str, Tensor]:
        """Shuffle value assignments only, holding fitted geometry and all IDs constant."""
        y, c = self.metric.labels, self.metric.classes
        if shuffle:
            gen = torch.Generator(device=y.device).manual_seed(self.seed + 7)
            y = y[torch.randperm(len(y), generator=gen, device=y.device)]
        data = {}
        if neighbors is not None:
            data["vote"] = _votes(neighbors, y, c)
        if self.column is not None:
            data.update(_rank_terms(self.x, y, query, c, self.column))
        return data
