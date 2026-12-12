"""Write U and leave-one-out K histograms into each active row via sparse addresses.

    RUNNER=study_selective_address GPUS=0,1,2 bash scripts/study_selective.sh a149_address \
        --profiles 1/4 1/2 --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs
    python scripts/study_selective_fair.py --name a149_address --summary st149_address

The same U-only partition and the original active labels are used in all
conditions. The shuffle control permutes only the added votes. All methods
pay for the usual K, P and Q states but add no context or support tokens.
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
from _selective_address import retrieve
from tabicl._model._anchor_calibration import RetrievalCalibration
from tabicl._model._anchor_contrast import write_contrast
from tabicl._model._anchor_distinct import LEAF_BUDGETS
from tabicl._model._anchor_graph import fit_graph
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows


# ---- Intervene on the original class vector, not the target or active row
NAMES = ("base", "rawprior", "active", "omitted", "joint", "gap", "replace", "shuffled", "rescaled", "shared")
MODES = tuple(tag + suffix for tag in NAMES for suffix in ("raw", "late"))
MODES += ("shallowjoint", "shallowother")


def _methods(
    args: argparse.Namespace, clf, x: Tensor, y: Tensor, seed: int, ids: Tensor, probes: Tensor,
    ledger: anchor.DeepLedger, teacher: Tensor, dense_cost: dict,
) -> Iterator[tuple]:
    n, c, k, p = len(y), clf.n_classes_, len(ids), len(probes)
    bank, query = x[:n], x[n:]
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
    tree = fit_graph(source.x, source.y, c, seed, stages, depth, bins, 16, sample, 3., rate, stable=True)
    evidence = retrieve(tree, y[ids], target, source.x, source.y, seed, args.mass)
    empty = fair._cost(depth=len(dense_cost["calls"]))
    yield "shallowjoint", evidence.joint[k + p:].log(), empty
    yield "shallowother", evidence.omitted[k + p:].log(), empty
    prior = tree.retrieve(target)[..., -1].softmax(1)
    values = {
        "base": torch.zeros_like(prior), "rawprior": prior, "active": evidence.active,
        "omitted": evidence.omitted, "joint": evidence.joint, "gap": evidence.joint - evidence.active,
        "replace": evidence.omitted - evidence.active, "shuffled": evidence.shuffled,
        "rescaled": evidence.rescaled, "shared": evidence.joint,
    }
    basis = model.y_encoder.weight[:, :c].float().T
    hot = torch.nn.functional.one_hot(y[ids].long(), c).float()
    k_prior = ((hot.sum(0) - hot) + 1. / c) / k
    u_prior = (torch.bincount(source.y.long(), minlength=c) + 1. / c) / (len(source.y) + 1)
    v_prior = (k * k_prior + len(source.y) * u_prior) / (len(source.y) + k)
    reference = {
        "active": k_prior, "joint": v_prior, "shuffled": v_prior, "shared": v_prior,
        "gap": v_prior - k_prior, "replace": u_prior - k_prior, "rescaled": v_prior,
    }
    for name, data in values.items():
        centered = data - (data[:k].mean(0) if name not in reference else reference[name].mean(0))
        if name in reference:
            centered[:k] = data[:k] - reference[name]
        message = centered @ basis
        query_gain = -.25 if name == "shared" else 0.

        def run() -> Tensor:
            z, q = write_contrast(active, hidden[0, k:], message, args.gain, query_gain)
            with torch.autocast(x.device.type, enabled=clf.inference_config_.ICL_CONFIG.use_amp):
                return read_context(model, z[None], q[None], c)[0] / clf.softmax_temperature

        scores, cost = ledger.measure(run)
        yield name + "raw", scores[p:], cost
        yield name + "late", visible.apply(scores), cost


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, attribution._plan)


def main() -> None:
    """Compare sparse posteriors and active-conditional differences."""
    parser = path.parser()
    parser.add_argument("--mass", type=float, default=2.)
    parser.add_argument("--gain", type=float, default=.75)
    args = parser.parse_args()
    if args.summary:
        fair.summarize(args.name, args.summary)
        return
    files = Path(__file__), Path(fair.__file__), Path(path.__file__), Path(__file__).with_name("_selective_address.py")
    anchor.evaluate(args, MODES, _outputs, files)


if __name__ == "__main__":
    main()
