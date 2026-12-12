"""Disentangle early and late label transfer with stable partitions.

    RUNNER=study_selective_path GPUS=3,4,5,6,7 bash scripts/study_selective.sh a141_path \
        --profiles 1/4 1/8 1/2 --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs
    python scripts/study_selective_fair.py --name a141_path --summary st141_path

All methods share K, P, U, transformed data and the query order. Permutation
changes only U labels. It preserves selected axes, the metric, the K mask,
class counts and probe truth. Shuffled leaf tables refit all splits. Pure
tree controls receive N, V, U or K rows as indicated. Full calibrated neural
controls include both the N-P and N forward passes in their ledger.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
import study_selective_attribution as attribution
import study_selective_evidence as setup
import study_selective_fair as fair
from tabicl._model._anchor_calibration import RetrievalCalibration, _center
from tabicl._model._anchor_distinct import LEAF_BUDGETS, DistinctIndex, LeafMemory
from tabicl._model._anchor_graph import fit_graph
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._anchor_memory import _complement
from tabicl._model._anchor_order import ConditionalOrder
from tabicl._model._tiled_context import tiled_logits


# ---- Label interventions with the deployed lookup
LOCAL = ("pool", "delta", "pair", "exact")
ALL = (*LOCAL, "tree", "gap")
MODES = (
    "subset", "temperature", "input", "permuted", "counts", "countsout", "output", "both",
    "wronginput", "wrongoutput", "wrongboth", "notree", "noreplay", "plain", "treesonly",
    "shallowN", "shallowV", "shallowU", "shallowK", "shallowplain", "shallownotree", "shallowboth",
    "fulltemp", "fullnotree", "fullplain", "fullboth",
)


@dataclass
class Evidence:
    """Two independent populations, sharing only training-fitted leaf and metric parameters."""

    probe: DistinctIndex
    production: DistinctIndex
    leaf: LeafMemory | None
    cal: Tensor
    test: Tensor
    truth: Tensor
    penalty: float

    @classmethod
    def fit(
        cls,
        index: RetrievalCalibration,
        order: ConditionalOrder,
        probes: Tensor,
        query: Tensor,
        seed: int,
        budget: str,
        penalty: float,
    ) -> Evidence:
        """Fit retrieval and calibration inputs without using any query labels."""
        leaf = None if budget == "none" else LeafMemory.fit(index, seed, budget, True, True)
        return cls(
            DistinctIndex.build(index, order, "unique", seed, True),
            DistinctIndex.build(index, order, "unique", seed, False),
            leaf, index.x[probes], query, index.y[probes], penalty,
        )

    def basis(self, scores: Tensor) -> tuple[dict, dict]:
        """Compute matching deep priors for every difference feature."""
        p = len(self.cal)
        a = self.probe.terms(self.cal, scores[:p])
        b = self.production.terms(self.test, scores[p:])
        if self.leaf is not None:
            a.update(self.leaf.terms(self.cal))
            b.update(self.leaf.terms(self.test))
        return a, b

    def apply(self, scores: Tensor, features: tuple[str, ...] = ALL) -> Tensor:
        """Fit a single supervised readout on held-out supports."""
        return fair._read(self.basis(scores), self.truth, features, self.penalty)


def _methods(
    args: argparse.Namespace, clf, x: Tensor, y: Tensor, seed: int, ids: Tensor, probes: Tensor,
    ledger: anchor.DeepLedger, teacher: Tensor, dense_cost: dict,
) -> Iterator[tuple]:
    n, c, k, p = len(y), clf.n_classes_, len(ids), len(probes)
    bank, query, truth = x[:n], x[n:], y[probes]
    depth = len(dense_cost["calls"])
    index = RetrievalCalibration.fit(bank, y, c, ids, probes, seed, args.adapt, True, args.representation)
    order = fair._order(index, seed)
    source = RankGroups.fit(bank, y, c, ids, probes, seed)
    target = torch.cat((bank[ids], bank[probes], query))
    omitted = _complement(torch.cat((ids, probes))[None], n)[0]
    gen = torch.Generator(device=x.device).manual_seed(seed + 7)
    mixed = y.clone()
    mixed[omitted] = y[omitted[torch.randperm(len(omitted), generator=gen, device=x.device)]]
    conf = order, probes, query, seed, args.budget, args.penalty
    visible = Evidence.fit(index, *conf)
    wrong = Evidence.fit(replace(index, y=mixed), *conf)
    empty = fair._cost(depth=depth)
    col = clf.model_.col_embedder
    width = col.feature_group_size if col.feature_group else 1
    v = index.visible

    def run(extra: Tensor | None = None) -> Tensor:
        out = tiled_logits(
            clf.model_, target[None], y[ids][None], clf.inference_config_, c, args.encoder, extra_groups=extra,
        )
        return out[0].float() / clf.softmax_temperature

    def read(basis: tuple[dict, dict], prefixes: tuple[str, ...] = ALL) -> Tensor:
        return fair._read(basis, truth, prefixes, args.penalty)

    stages, levels, bins, sample, rate = LEAF_BUDGETS[args.budget]
    for name, rows in (("N", torch.arange(n, device=x.device)), ("K", ids), ("U", omitted)):
        model = fit_graph(bank[rows], y[rows], c, seed, stages, levels, bins, 16, sample, 3., rate, stable=True)
        yield "shallow" + name, model.retrieve(query)[..., -1], empty
    yield "shallowV", visible.leaf.complete.retrieve(query)[..., -1], empty
    prior = _center((torch.bincount(y[v].long(), minlength=c) + 1.).log())
    plain = ("pool", "pair", "exact", "tree")
    simple = visible.basis(prior.expand(len(target) - k, -1))
    yield "shallowplain", read(simple, plain), empty
    yield "shallownotree", read(simple, LOCAL), empty
    yield "shallowboth", read(simple), empty

    raw, cost = ledger.measure(run)
    basis = visible.basis(raw)
    yield "subset", raw[p:], cost
    yield "temperature", read(basis, ("empty",)), cost
    yield "output", read(basis), cost
    for name, extra in attribution._inputs(source, mixed[omitted], target, k, width, seed):
        if name == "axis":
            continue
        scores, cost = ledger.measure(lambda: run(extra))
        basis = visible.basis(scores)
        if name == "shuffle":
            yield "permuted", scores[p:], cost
            yield "wronginput", read(basis), cost
            yield "wrongboth", wrong.apply(scores), cost
        elif name == "density":
            yield "counts", scores[p:], cost
            yield "countsout", read(basis), cost
        else:
            yield "input", scores[p:], cost
            yield "both", read(basis), cost
            yield "wrongoutput", wrong.apply(scores), cost
            yield "notree", read(basis, LOCAL), cost
            yield "noreplay", read(basis, (*LOCAL, "tree")), cost
            yield "plain", read(basis, plain), cost
            yield "treesonly", read(basis, ("tree", "gap")), cost

    holdout = torch.cat((bank[v], bank[probes]))
    cal, other = ledger.measure(lambda: setup._predict(clf, holdout, y[v], args.encoder))
    full_cost = fair._cost(dense_cost, other, depth=depth)
    basis = visible.basis(torch.cat((cal, teacher)))
    for name, prefixes in (("temp", ("empty",)), ("notree", LOCAL), ("plain", plain), ("both", ALL)):
        yield "full" + name, read(basis, prefixes), full_cost


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, attribution._plan)


def parser() -> argparse.ArgumentParser:
    """Return a common parser for fixed-path studies."""
    p = anchor.parser(("floor", "guided", "sample", "impact"))
    p.set_defaults(selectors=["floor"])
    p.add_argument("--limit", type=int, default=4096)
    p.add_argument("--penalty", type=float, default=24.)
    p.add_argument("--adapt", type=int, default=16)
    p.add_argument("--representation", choices=["hybrid", "normal"], default="hybrid")
    p.add_argument("--budget", choices=tuple(LEAF_BUDGETS), default="deep")
    return p


def main() -> None:
    """Validate all paths using actual measured calls and support slots."""
    args = parser().parse_args()
    if args.summary:
        fair.summarize(args.name, args.summary)
        return
    anchor.evaluate(args, MODES, _outputs, (Path(__file__), Path(fair.__file__), Path(attribution.__file__)))


if __name__ == "__main__":
    main()
