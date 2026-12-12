"""Attribute the U-only posterior write to the new evidence or to removing old evidence.

    RUNNER=study_selective_pullback GPUS=0,1,2 bash scripts/study_selective.sh a159_pullback \
        --profiles 1/4 1/2 --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs
    python scripts/study_selective_fair.py --name a159_pullback --summary st159_pullback

The first pass compares several fixed ridge strengths, hidden-space metrics,
and label-space charts. The outer probe fold never enters the write. A
second grid can stress the positive and negative controls on other seeds.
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
from study_selective_dual_share import SHARE, _plan
from _selective_posterior import OmittedPrior
from _selective_pullback import Pullback, coordinates
from tabicl._model._anchor_calibration import RetrievalCalibration
from tabicl._model._anchor_contrast import write_contrast
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows


# ---- Each tuple names the role, scale, forward and reverse penalties, geometry and transform
TRIALS = {
    "base": ("residual", 0., 1., .1, "identity", "log"),
    "align": ("residual", .5, 1., .1, "identity", "log"),
    "lift": ("lift", .5, 1., .1, "identity", "log"),
    "erase": ("erase", .5, 1., .1, "identity", "log"),
    "negative": ("residual", -.5, 1., .1, "identity", "log"),
    "low": ("residual", .25, 1., .1, "identity", "log"),
    "high": ("residual", .75, 1., .1, "identity", "log"),
    "small": ("residual", .5, .05, .1, "identity", "log"),
    "tight": ("residual", .5, .005, .1, "identity", "log"),
    "large": ("residual", .5, 5., .1, "identity", "log"),
    "wide": ("residual", .5, 1., .01, "identity", "log"),
    "damped": ("residual", .5, 1., 1., "identity", "log"),
    **{key: ("residual", .5, 1., .1, key, "log") for key in ("covariance", "inverse", "diagonal")},
    **{key: ("residual", .5, 1., .1, "identity", key) for key in ("prob", "root", "clip", "smooth")},
}


def _methods(
    args: argparse.Namespace, clf, x: Tensor, y: Tensor, seed: int, ids: Tensor, probes: Tensor,
    ledger: anchor.DeepLedger, teacher: Tensor, dense_cost: dict,
) -> Iterator[tuple]:
    n, c, k, p = len(y), clf.n_classes_, len(ids), len(probes)
    bank, query, truth = x[:n], x[n:], y[probes]
    index = RetrievalCalibration.fit(bank, y, c, ids, probes, seed, args.adapt, True, args.representation)
    source = RankGroups.fit(bank, y, c, ids, probes, seed, pairs=False)
    target = torch.cat((bank[ids], bank[probes], query))
    visible = path.Evidence.fit(index, fair._order(index, seed), probes, query, seed, args.budget, args.penalty)
    posterior = OmittedPrior.fit(source.x, source.y, c, seed, args.inner)
    prior = posterior.read(target)

    col = clf.model_.col_embedder
    width = col.feature_group_size if col.feature_group else 1
    model, amp = clf.model_.icl_predictor, clf.inference_config_.ICL_CONFIG.use_amp
    extra = next(a for tag, a in attribution._inputs(source, source.y, target, k, width, seed) if tag == "both")
    h = tiled_rows(clf.model_, target[None], y[ids][None], clf.inference_config_, args.encoder, extra_groups=extra)[0]
    with torch.autocast(x.device.type, enabled=amp):
        active = model.prepare_repr_cache(h[None, :k].clone(), y[ids][None])[0]
    for name in args.writes:
        kind, gain, ridge, inverse, metric, transform = TRIALS[name]
        yhat = coordinates(prior, transform)
        fit = Pullback.fit(h[:k], yhat[:k], ridge, inverse, metric)
        change = fit.message(h, yhat, kind)
        z, test = write_contrast(active, h[k:], change, gain, gain)

        def run() -> Tensor:
            with torch.autocast(x.device.type, enabled=amp):
                return read_context(model, z[None], test[None], c)[0] / clf.softmax_temperature

        scores, cost = ledger.measure(run)
        yield name + "raw", scores[p:], cost
        basis = visible.basis(scores)
        basis[0]["post"], basis[1]["post"] = prior[k:k + p], prior[k + p:]
        for suffix, fields in (("temp", ("empty",)), ("only", ("post",)), ("local", path.LOCAL), ("late", path.ALL)):
            yield name + suffix, fair._read(basis, truth, fields, args.penalty), cost


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, _plan)


def main() -> None:
    """Compare the components of the proposed hidden-state write."""
    parser = anchor.parser(tuple(SHARE))
    parser.set_defaults(selectors=["floor"])
    parser.add_argument("--limit", type=int, default=4096)
    parser.add_argument("--penalty", type=float, default=24.)
    parser.add_argument("--adapt", type=int, default=16)
    parser.add_argument("--representation", choices=("hybrid", "normal"), default="hybrid")
    parser.add_argument("--budget", choices=("deep", "wide"), default="deep")
    parser.add_argument("--inner", choices=("deep", "wide", "low", "none"), default="wide")
    parser.add_argument("--writes", choices=tuple(TRIALS), nargs="+", default=list(TRIALS))
    args = parser.parse_args()
    if args.summary:
        fair.summarize(args.name, args.summary)
        return
    extra_files = ("study_selective_dual_share.py", "_selective_posterior.py", "_selective_pullback.py")
    files = (Path(__file__), Path(fair.__file__), Path(path.__file__), *(Path(__file__).with_name(p) for p in extra_files))
    modes = tuple(tag + key for tag in args.writes for key in ("raw", "temp", "only", "local", "late"))
    anchor.evaluate(args, modes, _outputs, files)


if __name__ == "__main__":
    main()
