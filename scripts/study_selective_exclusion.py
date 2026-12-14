"""Can a single address book retain all other active labels?

    RUNNER=study_selective_exclusion GPUS=3,4,5,6,7 bash scripts/study_selective.sh a170_delete \
        --profiles 1/4 1/2 1/8 --sample_seeds 17 71 209 --selectors guided floor --encoder first --balance_jobs
    python scripts/study_selective_exclusion.py --name a170_delete --summary st170_delete

The metric, tree and order come from U minus R. In the last three
conditions, active features use every training label except their own.
The readout is either unchanged, refitted on R with the active rows
visible, or fitted on R with leave-one-out features from the same bank.
There is one joint context and no extra deep probes.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
import study_selective_attribution as attribution
import study_selective_fair as fair
from study_selective_dual_share import SHARE
from study_selective_probe_free import _choose
from tabicl._model._anchor_calibration import Calibration, RetrievalCalibration, _center
from tabicl._model._anchor_contrast import write_contrast
from tabicl._model._anchor_distinct import DistinctIndex
from tabicl._model._anchor_exclusion import exclude_labels
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._anchor_order import ConditionalOrder
from tabicl._model._anchor_posterior import OmittedPrior, Pullback
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows


# ---- Feature and label populations used to form each posterior
RESTORE = ("original", "half", "single", "visible", "jackknife")
MODES = ("base",) + tuple(prefix + key for key in RESTORE for prefix in (
    "shallow", "raw", "shift", "blend", "dual", "baseblend",
))


def _posteriors(
    args: argparse.Namespace, source: RankGroups, labels: Tensor, target: Tensor, seed: int,
) -> Iterator[tuple[str, Tensor, Tensor, Tensor]]:
    x, y, c, k = source.x, source.y, source.classes, len(labels)
    early = OmittedPrior.fit(x, y, c, seed, args.inner)
    key, query = target[:k], target[k:]
    yield "original", early.read(key), early.read(query), early.offset
    paired = OmittedPrior.fit(x, y, c, seed, args.inner, anchors=(key, labels))
    values = paired.read(target, k)

    def counts(a: Tensor) -> Tensor:
        return torch.bincount(a.long(), minlength=c)

    z, truth = torch.cat((x, key)), torch.cat((y, labels))
    offset = _center((counts(truth) + 1.).log())
    yield "half", values[:k], values[k:], offset
    del paired
    r = early.validation_ids
    mem = RetrievalCalibration.fit(x, y, c, r[:0], r, seed, 16, True, "hybrid")
    order = ConditionalOrder(*early.index.windows.columns, 0., 0.)
    rows = torch.arange(len(z), device=x.device)
    keep = torch.cat((early.fit_ids, rows[len(x):]))
    local = replace(mem, x=z, y=truth, visible=keep)
    single = DistinctIndex.build(local, order, "unique", seed, False, inverted_min_keys=1)
    active = exclude_labels(single, rows[len(x):], labels, counts(truth))
    if early.tree is not None:
        active.update(early.tree.terms(key))
    test = early._design(single, offset, early.tree, query)
    yield "single", early.reader.apply(active), early.reader.apply(test), offset
    # Calibrate with one additional holdout-only archive. It never serves Q.
    clean = DistinctIndex.build(local, order, "unique", seed, True, inverted_min_keys=1)
    prior = _center((counts(truth[keep]) + 1.).log())
    fit = early._design(clean, prior, early.tree, x[r])
    terms = ("pool", "pair", "exact", "tree")
    reader = Calibration.fit(fit, y[r], terms, 24.)
    yield "visible", reader.apply(active), reader.apply(test), offset
    # Instead use the same archive for R, subtracting each R label in turn.
    holdout = exclude_labels(single, r, y[r], counts(truth))
    if early.tree is not None:
        holdout.update(early.tree.terms(x[r]))
    reader = Calibration.fit(holdout, y[r], terms, 24.)
    yield "jackknife", reader.apply(active), reader.apply(test), offset


# ---- Original neural labels and exactly K+Q row positions
def _methods(
    args: argparse.Namespace, clf, x: Tensor, y: Tensor, seed: int, ids: Tensor, probes: Tensor,
    ledger: anchor.DeepLedger, teacher: Tensor, dense_cost: dict,
) -> Iterator[tuple]:
    n, c, k = len(y), clf.n_classes_, len(ids)
    bank, query = x[:n], x[n:]
    source = RankGroups.fit(bank, y, c, ids, probes, seed, pairs=False)
    if len(probes) or len(source.y) + k != n:
        raise ValueError("Every non-active row must be available to the input memory")
    target = torch.cat((bank[ids], query))

    def logprior(values: Tensor) -> Tensor:
        return _center((torch.bincount(values.long(), minlength=c) + 1.).log())

    shift = logprior(y) - logprior(y[ids])
    col = clf.model_.col_embedder
    width = col.feature_group_size if col.feature_group else 1
    model, amp = clf.model_.icl_predictor, clf.inference_config_.ICL_CONFIG.use_amp
    extra = next(a for tag, a in attribution._inputs(source, source.y, target, k, width, seed) if tag == "both")
    h = tiled_rows(clf.model_, target[None], y[ids][None], clf.inference_config_, args.encoder, extra_groups=extra)[0]
    with torch.autocast(x.device.type, enabled=amp):
        active = model.prepare_repr_cache(h[None, :k].clone(), y[ids][None])[0]

    def predict(z: Tensor, test: Tensor) -> tuple[Tensor, dict]:
        def run() -> Tensor:
            with torch.autocast(x.device.type, enabled=amp):
                return read_context(model, z[None], test[None], c)[0] / clf.softmax_temperature
        return ledger.measure(run)

    base, base_cost = predict(active, h[k:])
    yield "base", base, base_cost
    empty = fair._cost(depth=len(dense_cost["calls"]))
    for tag, given, delta, offset in _posteriors(args, source, y[ids], target, seed):
        prior = torch.cat((given, delta))
        fit = Pullback.fit(h[:k], given)
        change = fit.message(h, prior)
        scores, cost = predict(*write_contrast(active, h[k:], change, args.gain, args.gain))
        yield "shallow" + tag, delta, empty
        yield "raw" + tag, scores, cost
        yield "shift" + tag, scores + shift, cost
        corrected = delta + logprior(y) - offset
        yield "blend" + tag, .75 * scores + .25 * delta, cost
        yield "dual" + tag, .75 * (scores + shift) + .25 * corrected, cost
        yield "baseblend" + tag, .75 * (base + shift) + .25 * corrected, base_cost


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, _choose)


def _verify(record: dict, n: int, q: int, k: int) -> dict:
    """Require zero neural work for the teacher-only control, with the same active IDs."""
    if record["role"] == "shallow":
        if k or record["probes"] or not record["calls"] or any(
            sum(abs(v) for v in record[key]) for key in ("calls", "support", "query", "summary", "pairs", "query_pairs")
        ):
            raise ValueError("Unexpected neural work in shallow control")
        return dict(layers=len(record["calls"]), updates=0, summaries=0, calls=0, query_updates=0,
                    fraction=0., calibration_updates=0, state_ratio=0., total_pairs=0., pair_ratio=0., query_ratio=0.)
    return anchor._verify(record, n, q, k)


def main() -> None:
    """Compare refill policies on identical active rows."""
    parser = anchor.parser(tuple(SHARE))
    parser.set_defaults(selectors=["guided", "floor"])
    parser.add_argument("--limit", type=int, default=4096)
    parser.add_argument("--inner", choices=("deep", "wide", "low", "none"), default="wide")
    parser.add_argument("--gain", type=float, default=.5)
    args = parser.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary, _verify)
        return
    extra_files = ("study_selective_dual_share.py", "study_selective_probe_free.py")
    files = (Path(__file__), Path(fair.__file__), *(Path(__file__).with_name(p) for p in extra_files))
    anchor.evaluate(args, MODES, _outputs, files)


if __name__ == "__main__":
    main()
