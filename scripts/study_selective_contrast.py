"""Ablate a U-only conditional prior inside frozen label embeddings.

    RUNNER=study_selective_contrast GPUS=3,4,5,6,7 bash scripts/study_selective.sh a142_contrast \
        --profiles 1/4 1/8 1/2 --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs
    python scripts/study_selective_fair.py --name a142_contrast --summary st142_contrast

Replay one direct pass for each treatment. There is never a dense U by K
retrieval. K original labels remain attached to the same real rows.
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
from tabicl._model._anchor_contrast import label_contrast, write_contrast
from tabicl._model._anchor_distinct import LEAF_BUDGETS
from tabicl._model._anchor_graph import fit_graph
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows


# ---- Same row representation, different label contrasts
GAINS = {
    "base": (0., 0.), "subtract": (-.25, 0.), "residual": (-.75, 0.), "add": (.25, 0.),
    "strong": (.75, 0.), "probe": (0., .25), "hint": (0., .75), "anti": (0., -.25),
    "joint": (.25, .25), "correct": (-.25, .25), "reverse": (-.25, -.25),
}
MODES = tuple(name + suffix for name in GAINS for suffix in ("raw", "late", "extra"))
MODES += ("shallowbank", "shuffle", "shuffleraw")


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
    hidden = None
    for name, extra in attribution._inputs(source, source.y, target, k, width, seed):
        if name == "both":
            hidden = tiled_rows(clf.model_, target[None], y[ids][None], clf.inference_config_, args.encoder,
                                extra_groups=extra)
    model = clf.model_.icl_predictor
    with torch.autocast(x.device.type, enabled=clf.inference_config_.ICL_CONFIG.use_amp):
        active = model.prepare_repr_cache(hidden[:, :k].clone(), y[ids][None])[0]
    stages, depth, bins, sample, rate = LEAF_BUDGETS[args.budget]
    gen = torch.Generator(device=x.device).manual_seed(seed + 7)
    shuffled = source.y[torch.randperm(len(source.y), generator=gen, device=x.device)]

    def estimate(labels: Tensor) -> Tensor:
        if args.source == "axis":
            return _rank_terms(source.x, labels, target, c, source.order.first)["axis32"]
        tree = fit_graph(source.x, labels, c, seed, stages, depth, bins, 16, sample, 3., rate, stable=True)
        return tree.retrieve(target)[..., -1]

    def run(message: Tensor, gains: tuple[float, float]) -> Tensor:
        z, q = write_contrast(active, hidden[0, k:], message, *gains)
        with torch.autocast(x.device.type, enabled=clf.inference_config_.ICL_CONFIG.use_amp):
            return read_context(model, z[None], q[None], c)[0] / clf.softmax_temperature

    prior = estimate(source.y)
    yield "shallowbank", prior[k + p:], fair._cost(depth=len(dense_cost["calls"]))
    message = label_contrast(model, prior, k)
    for name, gains in GAINS.items():
        scores, cost = ledger.measure(lambda: run(message, gains))
        yield name + "raw", scores[p:], cost
        fit, test = visible.basis(scores)
        yield name + "late", fair._read((fit, test), truth, path.ALL, args.penalty), cost
        fit["conditional"] = prior[k:k + p]
        test["conditional"] = prior[k + p:]
        yield name + "extra", fair._read((fit, test), truth, (*path.ALL, "conditional"), args.penalty), cost

    other = label_contrast(model, estimate(shuffled), k)
    raw, cost = ledger.measure(lambda: run(other, GAINS["joint"]))
    yield "shuffleraw", raw[p:], cost
    yield "shuffle", visible.apply(raw), cost


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, attribution._plan)


def main() -> None:
    """Use an omitted-only spatial tree or a selected axis."""
    parser = path.parser()
    parser.add_argument("--source", choices=["tree", "axis"], default="tree")
    args = parser.parse_args()
    if args.summary:
        fair.summarize(args.name, args.summary)
        return
    anchor.evaluate(args, MODES, _outputs, (Path(__file__), Path(fair.__file__), Path(path.__file__)))


if __name__ == "__main__":
    main()
