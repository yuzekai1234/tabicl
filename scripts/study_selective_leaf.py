"""Evaluate full and omitted label updates on a common leaf partition.

    RUNNER=study_selective_leaf GPUS=3,4,5,6,7 bash scripts/study_selective.sh a136_leaf \
        --profiles 1/4 1/8 1/2 --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs
    python scripts/study_selective_fair.py --name a136_leaf --summary st136_leaf

The probe fold is absent from every tree fit and first-stage retrieval.
Full and shallow controls use exactly the same output terms with their
own matching initial logits. Only the active neural path uses input
features computed from the disjoint omitted bank.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
import study_selective_attribution as attribution
import study_selective_evidence as setup
import study_selective_fair as fair
from tabicl._model._anchor_boost import ResidualTables
from tabicl._model._anchor_calibration import RetrievalCalibration, _center
from tabicl._model._anchor_equality import EqualRows, equality_group
from tabicl._model._anchor_frequency import input_group
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._anchor_leaf import replay, signals
from tabicl._model._anchor_ties import TiedRows
from tabicl._model._routed_search import nearest_keys, score_cells
from tabicl._model._tiled_context import tiled_logits


# ---- Independent fits and aligned contrasts
TERMS = ("pool", "delta", "pair", "exact")
CONDITIONS = {
    "base": (), "omitted": ("omit",), "active": ("kept",), "visible": ("all",),
    "gap": ("gap",), "shared": ("all", "gap"), "independent": ("all", "kept"),
    "split": ("omit", "kept"), "union": ("all", "omit"),
}
SHARED = ("shallow", "full", "anchor")
MODES = ("shallowtree", "shallowomit", "shallowkept", "input", "subset")
MODES += tuple(role + name for role in SHARED for name in CONDITIONS)


def _signals(
    index: RetrievalCalibration, source: RankGroups, targets: Tensor, args: argparse.Namespace, seed: int,
) -> dict[str, Tensor]:
    """Train comparable spatial predictors on V, U and K. Refit K on V's partitions as well."""
    x, y, c = index.x, index.y, source.classes

    def train(z: Tensor, labels: Tensor) -> ResidualTables:
        return ResidualTables.fit(
            z, labels, c, seed, tuple(args.stages), args.depth, args.bins, args.candidates, args.sample,
            args.ridge, args.rate,
        )

    v, ids = index.visible, index.ids
    model = train(x[v], y[v])
    complete = model.retrieve(targets)
    same = replay(model, x[ids], y[ids], args.ridge, args.rate).retrieve(targets)
    omit = train(source.x, source.y).retrieve(targets)
    kept = train(x[ids], y[ids]).retrieve(targets)
    return (signals("all", complete) | signals("gap", complete - same)
            | signals("omit", omit) | signals("kept", kept))


def _books(
    index: RetrievalCalibration, probes: Tensor, query: Tensor, seed: int,
) -> tuple:
    """Build nearest distinct-key and direct equality evidence for both populations."""
    x, y, c = index.x, index.y, index.memory.classes
    order = fair._order(index, seed)
    active = torch.zeros_like(y, dtype=torch.bool)
    active[index.ids] = True

    def book(ids: Tensor, target: Tensor) -> tuple[TiedRows, Tensor, dict]:
        local, labels = x[ids], y[ids]
        tied = TiedRows.build(local, labels, c, active[ids], seed)
        keys = index.normalize(local[tied.representative])
        near = nearest_keys(keys, index.normalize(target), 64, score_cells(keys), precision=index.memory.precision)
        exact = equality_group(EqualRows.build(local, labels, c, seed).counts(target), "label")
        terms = order.terms(local, labels, target, c)
        return tied, near, terms | {"exact1": exact[..., 0], "exact16": exact[..., 1]}

    return book(index.visible, x[probes]), book(torch.arange(len(y), device=x.device), query)


def _methods(
    args: argparse.Namespace, clf, x: Tensor, y: Tensor, seed: int, ids: Tensor, probes: Tensor,
    ledger: anchor.DeepLedger, teacher: Tensor, dense_cost: dict,
) -> Iterator[tuple]:
    n, c, k, p = len(y), clf.n_classes_, len(ids), len(probes)
    bank, query, truth = x[:n], x[n:], y[probes]
    depth = len(dense_cost["calls"])
    index = RetrievalCalibration.fit(bank, y, c, ids, probes, seed, args.adapt, True, args.representation)
    source = RankGroups.fit(bank, y, c, ids, probes, seed)
    targets = torch.cat((bank[ids], bank[probes], query))
    books = _books(index, probes, query, seed)
    evidence = _signals(index, source, targets[k:], args, seed)
    offset = len(args.stages) - 1
    empty = fair._cost(depth=depth)
    for name, group in (("tree", "all"), ("omit", "omit"), ("kept", "kept")):
        yield "shallow" + name, evidence[group + str(offset)][p:], empty

    # Same coordinates for every full/anchor/shallow comparison.
    def outputs(mode: str, scores: Tensor, cost: dict) -> Iterator[tuple]:
        pair = []
        for (tied, near, ordered), part in zip(books, (slice(None, p), slice(p, None))):
            logits = scores[part]
            terms = tied.terms(logits, near, args.ties) | ordered
            pair.append({"deep": _center(logits)} | terms | {name: v[part] for name, v in evidence.items()})
        for name, groups in CONDITIONS.items():
            result = fair._read(tuple(pair), truth, (*TERMS, *groups), args.penalty)
            yield mode + name, result, cost

    v = index.visible
    prior = (torch.bincount(y[v].long(), minlength=c) + 1.).log()
    constant = prior.expand(len(targets) - k, -1)
    yield from outputs("shallow", constant, empty)

    def run(extra: Tensor | None = None) -> Tensor:
        out = tiled_logits(
            clf.model_, targets[None], y[ids][None], clf.inference_config_, c, args.encoder, extra_groups=extra,
        )
        return out[0].float() / clf.softmax_temperature

    bare, raw = ledger.measure(run)
    yield "subset", bare[p:], raw
    col = clf.model_.col_embedder
    width = col.feature_group_size if col.feature_group else 1
    extra = source.retrieve(targets, k, width, "axis")
    exact = EqualRows.build(source.x, source.y, c, seed)
    if exact.repeated >= .01:
        extra = torch.cat((extra, input_group(equality_group(exact.counts(targets)), k, width)), 2)
    student, cost = ledger.measure(lambda: run(extra))
    yield "input", student[p:], cost
    yield from outputs("anchor", student, cost)
    holdout = torch.cat((bank[v], bank[probes]))
    cal, other = ledger.measure(lambda: setup._predict(clf, holdout, y[v], args.encoder))
    yield from outputs("full", torch.cat((cal, teacher)), fair._cost(dense_cost, other, depth=depth))


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, attribution._plan)


def main() -> None:
    """Verify the pure shallow, selective and equally augmented full teacher paths."""
    p = anchor.parser(("floor", "guided", "sample", "impact"))
    p.set_defaults(selectors=["floor"])
    p.add_argument("--limit", type=int, default=4096)
    p.add_argument("--penalty", type=float, default=24.)
    p.add_argument("--adapt", type=int, default=16)
    p.add_argument("--representation", choices=["hybrid", "normal"], default="hybrid")
    p.add_argument("--ties", choices=["unique", "expand"], default="unique")
    p.add_argument("--stages", nargs="+", type=int, default=[4, 16, 48])
    p.add_argument("--depth", type=int, default=7)
    p.add_argument("--bins", type=int, default=64)
    p.add_argument("--rate", type=float, default=.25)
    p.add_argument("--ridge", type=float, default=3.)
    p.add_argument("--candidates", type=int, default=16)
    p.add_argument("--sample", type=int, default=16384)
    args = p.parse_args()
    if args.summary:
        fair.summarize(args.name, args.summary)
        return
    anchor.evaluate(args, MODES, _outputs, (Path(__file__), Path(fair.__file__), Path(attribution.__file__)))


if __name__ == "__main__":
    main()
