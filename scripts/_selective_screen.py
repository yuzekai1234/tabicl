"""Nested support comparisons for local and global evidence channels.

Use via study_selective_screen.py. Keep the task-global channels, including
any structured products. Compare adding the tree, local retrieval, or both
on the opposite active half only. A much more expensive neural audit is
never required, and one fixed set of weights applies to all new queries.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

import _selective_flop_context as work
from _selective_transfer_gate import _importance
import study_selective_polynomial as poly
from tabicl._model._anchor_fold import FoldReadout


# ---- The order is also the fixed tie break
NAMES = ("global", "tree", "local", "all")
OPTIONS = {
    "union": ("union", None),
    "both": ("both", None),
    "screen": ("union", "one"),
    "strict": ("union", "two"),
    "freely": ("union", "zero"),
    "smooth": ("union", "soft"),
    "sparse": ("both", "one"),
    "surer": ("both", "two"),
    "shared": ("both", "soft"),
    "plain": ("both", "global"),
    "steady": ("both", "stable"),
}


def _blocks(terms: Tensor, trees: int) -> tuple[Tensor, ...]:
    """Four nested or intersecting views. No outcome enters the partition."""
    if terms.ndim != 3 or trees <= 0 or terms.size(2) <= 10 + trees:
        raise ValueError("Expected local, tree and global channels")
    global_terms = terms[..., 10 + trees:]
    return global_terms, terms[..., 10:], torch.cat((terms[..., :10], global_terms), 2), terms


@dataclass
class Panel:
    """Calibrators with common support priors, regularization and class weights."""

    heads: tuple[FoldReadout, ...]
    trees: int

    @classmethod
    def fit(cls, terms: Tensor, y: Tensor, count: Tensor, k: int, trees: int) -> Panel:
        """Fit on precisely the visible labels."""
        return cls(tuple(FoldReadout.fit(x, y, count, k) for x in _blocks(terms, trees)), trees)

    def read(self, terms: Tensor) -> Tensor:
        """Return centered logits without selecting a source per query."""
        return torch.stack([h.apply(x) for h, x in zip(self.heads, _blocks(terms, self.trees))], 2)


@dataclass
class Selection:
    """A locked profile for either a support fold or all queries."""

    panel: Panel
    weights: Tensor

    def apply(self, terms: Tensor) -> Tensor:
        """Geometric mean of the profiles in the original class coordinate system."""
        return self.panel.read(terms) @ self.weights


def _review(
    scores: Tensor, y: Tensor, population: Tensor,
) -> Tensor:
    """Pair every channel combination with every other on the same audit rows."""
    if scores.shape != (len(y), len(population), len(NAMES)) or len(y) < 2:
        raise ValueError("Need one out-of-fold prediction per model and label")
    weights = _importance(y, population)
    logp = scores.log_softmax(1)
    rows = torch.arange(len(y), device=y.device)
    loss = -logp[rows, y.long()]
    gaps = loss[:, :, None] - loss[:, None, :]
    average = (weights[:, None, None] * gaps).sum(0)
    se = (weights[:, None, None] * (gaps - average)).square().sum(0).sqrt()
    return torch.stack((average, se))


def _pick(summary: Tensor, mode: str) -> Tensor:
    """Apply a fixed paired one-SE rule or a smooth shrinkage variant."""
    if summary.shape != (2, len(NAMES), len(NAMES)):
        raise ValueError("Unexpected pairwise summaries")
    mean, spread = summary
    best = mean[:, 0].argmin()
    gap = mean.index_select(1, best[None]).flatten()
    error = spread.index_select(1, best[None]).flatten()
    if mode in ("one", "two", "zero"):
        limit = {"one": 1., "zero": 0., "two": 2.}[mode]
        eligible = (gap <= limit * error + 1.e-7).float()
        return (torch.arange(len(NAMES), device=mean.device) == eligible.argmax()).float()
    if mode == "soft":
        margin = -gap / (error + 1.e-5)
        return (1.5 * margin + mean.new_tensor([1.5, .75, .75, 0.])).softmax(0)
    if mode == "global":
        return mean.new_tensor([1., 0., 0., 0.])
    if mode == "stable":
        # Only withhold the whole local block when its simplest competitor
        # is already within one standard error of the full design.
        keep = ((mean[0, -1] - spread[0, -1]) / (spread[0, -1] + 1.e-5)).clamp(0., 1.)
        return torch.stack((1. - keep, keep * 0., keep * 0., keep))
    raise ValueError("Unknown decision rule")


@dataclass
class Screen(poly.Expansion):
    """Vote only on the evidence families supported by a nested validation split."""

    decision: str | None = None
    allocation: Tensor | None = None
    audit_stats: Tensor | None = None

    @classmethod
    def build(cls, table: work.Table, ids: Tensor, seed: int, kind: str) -> Screen:
        """Restrict all K leakage paths from a receiving half, including model choice."""
        base, decision = OPTIONS[kind]
        obj = super().build(table, ids, seed, base)
        obj.decision = decision
        return obj

    def _nested(self, receive: Tensor, source: Tensor) -> Tensor:
        y, u, t = self.local.y, self.u_count, self.local.tree.size(2)
        k = len(y)
        summaries = []
        for i, j in ((0, 1), (1, 0)):
            fit, audit = (source.tensor_split(2)[v] for v in (i, j))
            terms = self.design(torch.cat((receive, audit)))
            panel = Panel.fit(terms[fit], y[fit], u, k, t)
            scores = panel.read(terms[audit])
            size = torch.bincount(y[fit].long(), minlength=len(u))
            summaries.append(_review(scores, y[audit], u + size * (k / len(fit))))
        # Fold scores share the same U bank. Keep the average uncertainty
        # instead of pretending the two audits are independent.
        return torch.stack(summaries).mean(0)

    def cross_fit(self) -> tuple[Tensor, Selection | FoldReadout]:
        """Distinguish support-level choice from table-level query prediction."""
        if not self.decision:
            return super().cross_fit()
        y, u, t = self.local.y, self.u_count, self.local.tree.size(2)
        k = len(y)
        if k < 12:
            raise ValueError("Not enough audit labels")
        scores = self.local.x.new_empty(k, len(u), dtype=torch.float32)
        first, second = self.order.tensor_split(2)
        reviews = []
        for receive, source in ((first, second), (second, first)):
            summary = self._nested(receive, source)
            reviews.append(summary)
            options = self.design(receive)
            panel = Panel.fit(options[source], y[source], u, k, t)
            choice = Selection(panel, _pick(summary, self.decision))
            scores[receive] = choice.apply(options[receive])
        self.audit_stats = torch.stack(reviews)
        final = self.audit_stats.mean(0)
        self.allocation = torch.stack([_pick(s, self.decision) for s in [*reviews, final]])
        return scores, Selection(Panel.fit(self.design(self.order[:0]), y, u, k, t), self.allocation[2])

    def counts(self) -> dict:
        """Report evidence choices and paired losses, separately from the test scores."""
        values = super().counts()
        if self.allocation is not None:
            weights = self.allocation.tolist()
            values.update({f"select_{name}_{i}": r[j] for i, r in enumerate(weights) for j, name in enumerate(NAMES)})
            mean, error = self.audit_stats.mean(0)[:, :, -1].tolist()
            values.update({f"gap_{name}": v for name, v in zip(NAMES, mean)})
            values.update({f"std_{name}": v for name, v in zip(NAMES, error)})
        return values
