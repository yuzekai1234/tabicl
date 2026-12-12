"""When can the omitted-bank estimator safely read back its own calibration rows?

    RUNNER=study_selective_restored GPUS=3,4,5,6,7 bash scripts/study_selective.sh a162_restore \
        --profiles 1/4 1/8 1/2 --sample_seeds 17 71 209 --selectors guided floor --encoder first --balance_jobs
    python scripts/study_selective_restored.py --name a162_restore --summary st162_restore

There are no neural calibration queries. Freeze the posterior calibrated
inside U. At deployment, compare restoring its internal holdout, restoring
K only to query memory, and disjoint halves of K for the active messages.
No row can look up its own label. All reported raw predictions are produced
by one run of the unchanged neural decoder.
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
from tabicl._model._anchor_calibration import RetrievalCalibration, _center
from tabicl._model._anchor_contrast import write_contrast
from tabicl._model._anchor_distinct import DistinctIndex, LeafMemory
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._anchor_order import ConditionalOrder
from tabicl._model._anchor_posterior import OmittedPrior, Pullback
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows


# ---- Feature and label populations used to form each posterior
RESTORE = ("original", "omitted", "partial", "restored", "fold", "half", "tree", "complete")
MODES = ("base",) + tuple(prefix + key for key in RESTORE for prefix in (
    "shallow", "raw", "shift", "blend", "dual", "baseblend",
))


def _posteriors(
    args: argparse.Namespace, source: RankGroups, labels: Tensor, target: Tensor, seed: int,
) -> Iterator[tuple[str, Tensor, Tensor, Tensor]]:
    x, y, c, k = source.x, source.y, source.classes, len(labels)
    early = OmittedPrior.fit(x, y, c, seed, args.inner)
    key, query = target[:k], target[k:]
    gen = torch.Generator(device=x.device).manual_seed(seed + 143)
    halves = torch.randperm(k, device=x.device, generator=gen).tensor_split(2)
    empty = early.validation_ids[:0]
    # Recover the metric, keeping ordering, score scale and teacher fixed.
    mem = RetrievalCalibration.fit(x, y, c, empty, early.validation_ids, seed, 16, True, "hybrid")
    if not torch.equal(early.fit_ids, mem.visible):
        raise ValueError("Mismatched internal split")
    order = ConditionalOrder(*early.index.windows.columns, 0., 0.)

    def restore(z: Tensor, truth: Tensor, tree: bool) -> tuple[OmittedPrior, Tensor]:
        local = replace(mem, x=z, y=truth, visible=torch.arange(len(z), device=x.device))
        archive = DistinctIndex.build(local, order, "unique", seed, False, inverted_min_keys=1)
        offset = _center((torch.bincount(truth.long(), minlength=c).float() + 1.).log())
        leaves = early.tree
        if tree and leaves is not None:
            leaves = LeafMemory.fit(local, seed, args.inner, False, x.is_cuda)
        return replace(early, index=archive, tree=leaves, offset=offset), offset

    initial = early.read(target)
    yield "original", initial[:k], initial[k:], early.offset
    omitted, offset = restore(x, y, False)
    used = omitted.read(target)
    yield "omitted", used[:k], used[k:], offset

    all_x, all_y = torch.cat((x, key)), torch.cat((y, labels))
    full, offset = restore(all_x, all_y, False)
    read = full.read(query)
    yield "partial", initial[:k], read, offset
    yield "restored", used[:k], read, offset
    cross = torch.empty_like(used[:k])
    proxy = []
    for inside, outside in (halves, halves[::-1]):
        part = restore(torch.cat((x, key[inside])), torch.cat((y, labels[inside])), False)[0]
        values = part.read(torch.cat((key[outside], query)))
        cross[outside] = values[:len(outside)]
        proxy.append(values[len(outside):])
    yield "fold", cross, read, offset
    yield "half", cross, torch.stack(proxy).mean(0), offset
    updated = restore(all_x, all_y, True)[0].read(query)
    yield "tree", used[:k], updated, offset
    yield "complete", cross, updated, offset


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
