"""Query-local label evidence at multiple length scales, with fixed K deep states.

Keys use features only. Class labels are values, so retrieval does not reward
matching the label embedding of a selected row. A matched active-only read
quantifies which of these votes are already represented by the small context.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from ._reader import ResidualReader
from ._selective import RowMemory, read_context, stratified_indices
from .learning import ICLearning


def _normalized(x: Tensor, scale: Tensor, mean: Tensor) -> Tensor:
    """Angular map that preserves the raw distance to the training mean."""
    z = ((x.float() - mean) / scale.clamp_min(1e-5)).clamp(-6, 6)
    return F.normalize(F.pad(z, (0, 1), value=z.size(1)**0.5), dim=-1)


def _votes(scores: Tensor, y: Tensor, classes: int, scales: tuple[int, ...]) -> Tensor:
    """Posterior probabilities for independent query rows and several numbers of neighbors."""
    size = min(max(scales), len(y))
    top = scores.topk(size, dim=1).indices
    counts = F.one_hot(y[top].long(), classes).float().cumsum(1)
    chosen = torch.tensor(scales, device=y.device, dtype=torch.long).clamp_max(size)
    return (counts[:, chosen - 1] + 1 / classes) / (chosen[None, :, None] + 1)


@dataclass
class Votes:
    """Multi-scale class posteriors, shape (queries, scales, classes)."""

    complete: Tensor
    active: Tensor | None

    @classmethod
    def read(
        cls,
        x: Tensor,
        y: Tensor,
        ids: Tensor,
        classes: int,
        scales: tuple[int, ...] = (1, 4, 16, 64),
    ) -> Votes:
        """Search the whole feature memory and the active context using the same metric."""
        n = len(y)
        if len(x) <= n or not 0 < len(ids) <= n or min(scales) <= 0:
            raise ValueError("Expected training and query rows, active IDs and positive scales")
        return VoteIndex.fit(x[:n], y, classes).lookup(x[n:], ids, scales)

    def combine(self, logits: Tensor, mode: str) -> Tensor:
        """Compare equal-weight multi-scale interpolation with a matched log-odds correction."""
        all_log = self.complete.log().mean(1)
        if mode == "vote":
            if self.active is None:
                raise ValueError("A matched correction requires active-only votes")
            return logits + 0.45 * (all_log - self.active.log().mean(1))
        if mode == "pool":
            return 0.75 * logits + 0.25 * 0.9 * all_log
        raise ValueError("Unknown evidence rule")


@dataclass
class VoteIndex:
    """Reusable support geometry for retrieving label evidence across calls."""

    keys: Tensor
    labels: Tensor
    scale: Tensor
    mean: Tensor
    classes: int

    @classmethod
    def fit(cls, x: Tensor, labels: Tensor, classes: int) -> VoteIndex:
        """Fit the feature metric exclusively on training data."""
        if len(x) != len(labels) or not len(x):
            raise ValueError("Expect aligned training features and labels")
        with torch.autocast(x.device.type, enabled=False):
            scale, mean = torch.std_mean(x.float(), dim=0, correction=0)
            return cls(_normalized(x, scale, mean).T, labels.long(), scale, mean, classes)

    def lookup(
        self,
        x: Tensor,
        ids: Tensor | None = None,
        scales: tuple[int, ...] = (1, 4, 16, 64),
    ) -> Votes:
        """Look up new rows independently. Pooling can skip the active-only search."""
        with torch.autocast(x.device.type, enabled=False):
            q = _normalized(x, self.scale, self.mean)
            complete, active = [], []
            for part in q.split(max(1, min(8192, 2**22 // len(self.labels)))):
                sim = part @ self.keys
                complete.append(_votes(sim, self.labels, self.classes, scales))
                if ids is not None:
                    active.append(_votes(sim[:, ids], self.labels[ids], self.classes, scales))
            return Votes(torch.cat(complete), torch.cat(active) if active else None)


def evidence_logits(
    predictor: ICLearning,
    reader: ResidualReader | None,
    memory: RowMemory,
    k: int,
    seed: int,
    mode: str,
    ids: Tensor | None = None,
) -> Tensor:
    """Read real local labels, using either a standard or a distilled deep head."""
    if memory.raw is None:
        raise ValueError("Missing feature rows for retrieval")
    if ids is None:
        ids = stratified_indices(memory.labels, k, seed)
    n = len(memory.labels)
    bank = VoteIndex.fit(memory.raw[:n], memory.labels, memory.n_classes)
    votes = bank.lookup(memory.raw[n:], ids if mode == "vote" else None)
    if reader is None:
        logits = read_context(predictor, memory.support[ids][None], memory.query[None], memory.n_classes)[0]
    else:
        logits = reader(
            predictor, memory.support[None], memory.keys[None], memory.query[None], ids[None], raw=memory.raw[None]
        )[0, :, :memory.n_classes]
    return votes.combine(logits, mode)
