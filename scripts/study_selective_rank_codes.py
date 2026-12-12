"""Encode local label ranks reversibly before the first ICL interaction.

    RUNNER=study_selective_rank_codes GPUS=3,4,5,6,7 bash scripts/study_selective.sh a143_codes \
        --profiles 1/4 1/2 --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs
    python scripts/study_selective_fair.py --name a143_codes --summary st143_codes

Alternative mechanism diagnostic. A prior from U defines a different
permutation of the same C classes at each input. K uses its known labels
in this local alphabet. Returned logits are always decoded back to the
original classes using only features and the U-derived prior. These
experiments do not modify the main classifier's real labels.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
import study_selective_attribution as attribution
import study_selective_fair as fair
import study_selective_path as path
from tabicl._model._anchor_calibration import RetrievalCalibration, _rank_terms
from tabicl._model._anchor_distinct import LEAF_BUDGETS
from tabicl._model._anchor_graph import fit_graph
from tabicl._model._anchor_groups import GroupScale, RankGroups
from tabicl._model._tiled_context import tiled_logits


# ---- Outcome coding on a prior that saw no K row
CODES = ("fixed", "local", "peak", "confident", "shuffled")
MODES = tuple(name + suffix for name in CODES for suffix in ("raw", "late", "extra"))
MODES += ("rawnative", "rawlocal", "latenative", "latelocal", "rawplain", "lateplain")


def _code(prior: Tensor, name: str) -> Tensor:
    """Return the new class of each original label at each row."""
    classes = prior.size(1)
    raw = torch.arange(classes, device=prior.device).expand_as(prior)
    if name == "fixed":
        return raw
    if name == "peak":
        return (raw - prior.argmax(dim=1, keepdim=True)) % classes
    code = prior.argsort(dim=1, descending=True, stable=True).argsort(1)
    if name == "confident":
        code = torch.where(prior.softmax(1).amax(1, keepdim=True) > .8, code, raw)
    return code


def _methods(
    args: argparse.Namespace, clf, x: Tensor, y: Tensor, seed: int, ids: Tensor, probes: Tensor,
    ledger: anchor.DeepLedger, teacher: Tensor, dense_cost: dict,
) -> Iterator[tuple]:
    n, c, k, p = len(y), clf.n_classes_, len(ids), len(probes)
    bank, query, truth = x[:n], x[n:], y[probes]
    index = RetrievalCalibration.fit(bank, y, c, ids, probes, seed, args.adapt, True, args.representation)
    source = RankGroups.fit(bank, y, c, ids, probes, seed)
    target = torch.cat((bank[ids], bank[probes], query))
    visible = path.Evidence.fit(index, fair._order(index, seed), probes, query, seed, args.budget, args.penalty)
    col = clf.model_.col_embedder
    width = col.feature_group_size if col.feature_group else 1
    native = next(a for name, a in attribution._inputs(source, source.y, target, k, width, seed) if name == "both")
    stages, depth, bins, sample, rate = LEAF_BUDGETS[args.budget]
    gen = torch.Generator(device=x.device).manual_seed(seed + 7)
    perm = source.y[torch.randperm(len(source.y), generator=gen, device=x.device)]

    def estimate(labels: Tensor) -> Tensor:
        if args.source == "axis":
            return _rank_terms(source.x, labels, target, c, source.order.first)["axis32"]
        tree = fit_graph(source.x, labels, c, seed, stages, depth, bins, 16, sample, 3., rate, stable=True)
        return tree.retrieve(target)[..., -1]

    def run(code: Tensor, extra: Tensor | None) -> Tensor:
        encoded = code[:k].gather(1, y[ids, None].long()).squeeze(1)
        back = code[:k].argsort(1).gather(1, encoded[:, None])[:, 0]
        if not torch.equal(back, y[ids].long()):
            raise ValueError("Label coding is not reversible")
        raw = tiled_logits(
            clf.model_, target[None], encoded[None], clf.inference_config_, c, args.encoder, extra_groups=extra,
        )
        return raw[0].float().gather(1, code[k:]) / clf.softmax_temperature

    prior, shuffled = estimate(source.y), estimate(perm)
    # Supply sorted margins, without the address of the most likely class.
    sorted_prob = prior.softmax(1).sort(dim=1, descending=True).values
    gap = sorted_prob[:, 0] - sorted_prob[:, 1]
    entropy = -(sorted_prob * prior.log_softmax(1).sort(1, descending=True).values).sum(1)
    parts = torch.stack((sorted_prob[:, 0], gap, entropy, sorted_prob.square().sum(1)), dim=1)
    # A single extra group regardless of the number of classes.
    group = parts[:, torch.arange(width, device=x.device) % parts.size(1)][:, None]
    margins = GroupScale.fit(group, k).transform(group)
    augmented = torch.cat((native, margins), dim=2)
    for name in CODES:
        code = _code(shuffled if name == "shuffled" else prior, name)
        scores, cost = ledger.measure(lambda: run(code, augmented))
        yield name + "raw", scores[p:], cost
        a, b = visible.basis(scores)
        yield name + "late", fair._read((a, b), truth, path.ALL, args.penalty), cost
        a["conditional"], b["conditional"] = prior[k:k + p], prior[k + p:]
        yield name + "extra", fair._read((a, b), truth, (*path.ALL, "conditional"), args.penalty), cost
    for mode, name, extra in (("native", "fixed", native), ("local", "local", native), ("plain", "local", None)):
        code = _code(prior, name)
        scores, cost = ledger.measure(lambda: run(code, extra))
        yield "raw" + mode, scores[p:], cost
        yield "late" + mode, visible.apply(scores), cost


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, attribution._plan)


def main() -> None:
    """Measure local target codes under matched contexts and decoders."""
    parser = path.parser()
    parser.add_argument("--source", choices=["tree", "axis"], default="tree")
    args = parser.parse_args()
    if args.summary:
        fair.summarize(args.name, args.summary)
        return
    anchor.evaluate(args, MODES, _outputs, (Path(__file__), Path(fair.__file__), Path(path.__file__)))


if __name__ == "__main__":
    main()
