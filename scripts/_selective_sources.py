"""Shared masks and active-only references for the per-fold reliability study.

Use via study_selective_reliability.py. All feature sources have the same
U and K partition. Every held K label is removed before its features and
the features of its calibration split are constructed.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

import _selective_flop_context as work
from _selective_key_memory import KeyMemory
from _selective_moments import ClassMoments, GlobalEvidence
from _selective_reliable import Credit
from _selective_shallow_flops import ReaderMeter
from tabicl._model._anchor_fold import FoldBank, FoldGeometry, FoldReadout


# ---- Controls can omit training the trees or zero out whole blocks of evidence
KINDS = ("base", "pair", "moment", "union", "notree", "retrieve", "tree", "globalonly", "novote")


@dataclass
class Source:
    """One shallow design with the exact K masks available for nested audits."""

    kind: str
    local: FoldBank
    extra: KeyMemory | GlobalEvidence | None
    fixed: Tensor | None
    order: Tensor
    u_count: Tensor

    @classmethod
    @torch.no_grad()
    def build(cls, table: work.Table, ids: Tensor, seed: int, kind: str) -> Source:
        """Construct a support-only channel collection and one retrieval index."""
        if kind not in KINDS:
            raise ValueError("Invalid ablation")
        keep = torch.ones(len(table.y), dtype=torch.bool, device=ids.device)
        keep[ids] = False
        x, y, c = table.x[keep], table.y[keep], table.c
        a, b = table.x[ids], table.y[ids]
        u_count = torch.bincount(y.long(), minlength=c)
        config = "none" if kind in ("notree", "retrieve", "globalonly") else "wide"
        geometry = FoldGeometry.fit(x, y, c, seed, config, 16, False)
        local = FoldBank.build(geometry, a, b)
        extra = None
        if kind in ("pair", "union", "notree", "globalonly", "novote"):
            extra = KeyMemory.fit(x, y, c)
        if kind in ("moment", "union", "notree", "globalonly", "novote"):
            prior = (u_count.float() + 1.) / (len(y) + c)
            extra = GlobalEvidence(ClassMoments.fit(x, y, c), prior, extra)
        fixed = extra.read(a) if extra is not None else None
        rng = torch.Generator(device=x.device).manual_seed(seed + 143)
        order = torch.randperm(len(a), generator=rng, device=x.device)
        return cls(kind, local, extra, fixed, order, u_count)

    def _terms(self, basic: Tensor, more: Tensor | None) -> Tensor:
        # The index is still computed in the channel-removal controls.
        # Charge it even when its vote columns are dropped.
        if self.kind == "globalonly":
            return more
        if self.kind in ("novote", "tree"):
            basic = basic[..., 10:]
        return torch.cat((basic, more), 2) if more is not None else basic

    def design(self, held: Tensor) -> Tensor:
        """Return K training features with masked identities and leave-self-out."""
        return self._terms(self.local.training(held), self.fixed)

    def predict(self, x: Tensor) -> Tensor:
        """Address queries independently; new rows never vote for one another."""
        return self._terms(self.local.predict(x), self.extra.read(x) if self.extra is not None else None)

    def cross_fit(self) -> tuple[Tensor, FoldReadout]:
        """Two opposite-fold estimators and one complete estimator solely for queries."""
        left, right = self.order.tensor_split(2)
        y, k = self.local.y, len(self.order)
        scores = self.local.x.new_empty(k, len(self.u_count), dtype=torch.float32)
        for fit, held in ((left, right), (right, left)):
            terms = self.design(held)
            head = FoldReadout.fit(terms[fit], y[fit], self.u_count, k)
            scores[held] = head.apply(terms[held])
        return scores, FoldReadout.fit(self.design(self.order[:0]), y, self.u_count, k)

    def audit(self, h: Tensor) -> tuple[Credit, dict]:
        """Audit prior to any label addition, at fixed encoded H and fixed partition."""
        meter = ReaderMeter()
        with meter.phase("write"):
            credit = Credit.estimate(self.order, h, self.local.y, self.u_count, self.design)
        return credit, meter.report()


@torch.no_grad()
def prepare(table: work.Table, ids: Tensor, seed: int, kind: str) -> tuple[Source, Tensor, dict]:
    """Bill the real reader effort once, separating table work and new rows."""
    meter = ReaderMeter()
    with meter.hooks():
        with meter.phase("prepare"):
            src = Source.build(table, ids, seed, kind)
            scores, final = src.cross_fit()
        with meter.phase("query"):
            output = torch.cat((scores, final.apply(src.predict(table.query))))
    return src, output, meter.report()
