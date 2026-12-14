"""Measure frequent feature products with one support budget, query set and trace.

    python scripts/study_selective_polynomial.py --name high --collection uci --devices 0 \
        --names Connect4 --profiles 4 --seeds 17 --kinds union linear second third fourth shuffle both \
        --rules resolution guard --execute
    python scripts/report_selective_flops.py --name high --summary high_ledgers

All runs after initial opening of a suite are exploratory. The candidate
list never branches on dataset name, support outcomes on other datasets
or the query distribution. The separately scored readout does not incur
an additional deep forward.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator
from unittest.mock import patch

import torch
from torch import Tensor

import _selective_flop_context as work
import _selective_itemsets as items
import _selective_orbits as symbols
import _selective_sources as sources
import study_selective_reliability as entry
from _selective_experiment import launch


# ---- Prefix widths, sample doses and explicit mechanism controls
DEPTH = {"linear": 1, "second": 2, "third": 3, "fourth": 4, "shuffle": 4, "few": 4, "half": 4,
         "weak": 4, "firm": 4, "both": 4, "total": 4, "alone": 4}
KINDS = ("union", "orbit", "visible", "scrambled", *DEPTH)
PARENT = sources.Source
PREPARE = sources.prepare
ACTIVE = entry._active


@dataclass
class Expansion(PARENT):
    """Combine an omitted-only interaction read and an optional fold-aware histogram."""

    vocabulary: items.Interaction | None = None
    grouping: symbols.OrbitMemory | None = None
    cached: Tensor | None = None
    solo: bool = False

    @classmethod
    @torch.no_grad()
    def build(cls, table: work.Table, ids: Tensor, seed: int, kind: str) -> Expansion:
        """Build one shared reference. The new supervised coefficients only see U."""
        if kind not in KINDS:
            raise ValueError("Unregistered feature family")
        src = super().build(table, ids, seed, "union")
        data = src.local.geometry.calibration
        x, y, c, k = data.x, data.y, len(src.u_count), len(ids)
        if kind in DEPTH:
            src.vocabulary = items.Interaction.fit(
                x, y, c, seed, DEPTH[kind], shuffle=kind == "shuffle",
                fraction={"few": 4, "half": 2}.get(kind, 1), penalty={"weak": .5, "firm": 18.}.get(kind, 3.),
            )
            src.cached = src.vocabulary.read(src.local.x)
            src.solo = kind == "alone" and bool(src.vocabulary.terms)
        if kind in ("orbit", "both", "total", "visible", "scrambled"):
            src.grouping = symbols.OrbitMemory.fit(
                torch.cat((x, src.local.x)), torch.cat((y, src.local.y)), c, k, seed,
                scramble=kind == "scrambled", active_only=kind in ("visible", "total"),
            )
        return src

    def design(self, held: Tensor) -> Tensor:
        """Hide both the recipient and its audit fold, if present."""
        if self.solo:
            return self.cached
        terms = [super().design(held)]
        if self.grouping is not None:
            terms.append(self.grouping.training(held))
        if self.cached is not None:
            terms.append(self.cached)
        return torch.cat(terms, 2)

    def predict(self, x: Tensor) -> Tensor:
        """Use the very same features with all K votes made visible to external queries."""
        base = super().predict(x)
        if self.solo:
            return self.vocabulary.read(x)
        terms = [base]
        if self.grouping is not None:
            terms.append(self.grouping.read(x))
        if self.vocabulary is not None:
            terms.append(self.vocabulary.read(x))
        return torch.cat(terms, 2)

    def counts(self) -> dict:
        """Record actual selected width and the number of support-only fit rows."""
        extra = self.vocabulary
        groups = self.grouping
        terms = extra.terms if extra is not None else ()
        return dict(poly_rows=extra.rows if extra is not None else 0,
                    orbit_fields=groups.width if groups is not None else 0,
                    **{f"terms_{j+1}": len(terms[j]) if len(terms) > j else 0 for j in range(4)})


# ---- Score the already-finished shallow predictions only after all arms are fixed
def _active(table: work.Table, *args, **kwargs) -> Iterator[dict]:
    info, predicted = {}, []

    def prepare(*params):
        src, scores, report = PREPARE(*params)
        info.update(src.counts())
        predicted.append(scores[len(src.order):])
        return src, scores, report

    with patch.object(sources, "prepare", prepare):
        rows = list(ACTIVE(table, *args, **kwargs))
    if len(predicted) != 1:
        raise ValueError("Expected exactly one read")
    for key, value in table.metrics(predicted[0]).items():
        if key in ("auc", "logloss", "acc"):
            info["shallow_" + key] = value
    for row in rows:
        yield dict(**row, **info)


@contextmanager
def _session() -> Iterator[None]:
    with entry._session(), patch.object(sources, "Source", Expansion), patch.object(entry, "_active", _active):
        yield


MODULES = (items, symbols, sources, entry, entry.reliable, entry.proxy)


if __name__ == "__main__":
    launch(__file__, __doc__, kinds=KINDS, writes=entry.RULES, modules=MODULES, session=_session)
