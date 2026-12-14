"""Share one omitted-row fit between input geometry and probe readout.

    RUNNER=study_selective_shared_bank GPUS=3,4,5,6,7 bash scripts/study_selective.sh a168_share \
        --profiles 1/4 1/2 1/8 --sample_seeds 17 71 209 --selectors guided floor --encoder first --balance_jobs
    python scripts/study_selective_shared_bank.py --name a168_share --summary st168_share

Divide active rows into two halves. They can see the opposite labels in
shallow memory. Both calibration and production queries use both archives.
All controls use a single neural context of K supports plus P+Q queries.
The deep readout never supplies a key for the input message.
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
from study_selective_dual_share import SHARE, _plan
from tabicl._model._anchor_calibration import RetrievalCalibration, _center
from tabicl._model._anchor_contrast import write_contrast
from tabicl._model._anchor_distinct import DistinctIndex
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._anchor_order import ConditionalOrder
from tabicl._model._anchor_posterior import OmittedPrior, Pullback
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows


# ---- Cross-read shallow features and posterior
MODES = ("shallowprior",) + tuple(prefix + key for prefix in ("base", "align") for key in (
    "raw", "shift", "dual", "balance", "score", "pool", "all", "delta",
))


def _features(
    args: argparse.Namespace, source: RankGroups, labels: Tensor, target: Tensor, seed: int,
) -> tuple[dict[str, Tensor], Tensor]:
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

    parts = {}
    for inside, outside in (halves, halves[::-1]):
        z, truth = torch.cat((x, key[inside])), torch.cat((y, labels[inside]))
        rows = torch.arange(len(z), device=x.device)
        local = replace(mem, x=z, y=truth, ids=rows[len(x):], visible=rows)
        archive = DistinctIndex.build(local, order, "unique", seed, False, inverted_min_keys=1)
        offset = _center((torch.bincount(truth.long(), minlength=c).float() + 1.).log())
        design = early._design(archive, offset, None, torch.cat((key[outside], query)))
        if not parts:
            parts = {name: values.new_zeros((len(target), c)) for name, values in design.items()}
        for name, values in design.items():
            parts[name][outside] = values[:len(outside)]
            parts[name][k:] += .5 * values[len(outside):]
    if early.tree is not None:
        parts.update(early.tree.terms(target))
    return parts, early.reader.apply(parts)


# ---- Original neural labels and exactly K+P+Q row positions
def _methods(
    args: argparse.Namespace, clf, x: Tensor, y: Tensor, seed: int, ids: Tensor, probes: Tensor,
    ledger: anchor.DeepLedger, teacher: Tensor, dense_cost: dict,
) -> Iterator[tuple]:
    n, c, k = len(y), clf.n_classes_, len(ids)
    bank, query = x[:n], x[n:]
    source = RankGroups.fit(bank, y, c, ids, probes, seed, pairs=False)
    p = len(probes)
    if not p or len(source.y) + k + p != n:
        raise ValueError("Expected disjoint active, probe and omitted roles")
    target = torch.cat((bank[ids], bank[probes], query))
    parts, posterior = _features(args, source, y[ids], target, seed)
    yield "shallowprior", posterior[k + p:], fair._cost(depth=len(dense_cost["calls"]))

    def logprior(values: Tensor) -> Tensor:
        return _center((torch.bincount(values.long(), minlength=c) + 1.).log())

    shift = logprior(torch.cat((source.y, y[ids]))) - logprior(y[ids])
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

    change = Pullback.fit(h[:k], posterior[:k]).message(h, posterior)
    for tag, gain in (("base", 0.), ("align", args.gain)):
        scores, cost = predict(*write_contrast(active, h[k:], change, gain, gain))
        yield tag + "raw", scores[p:], cost
        yield tag + "shift", scores[p:] + shift, cost
        yield tag + "dual", .75 * (scores[p:] + shift) + .25 * posterior[k + p:], cost
        terms = {name: values[k:] for name, values in parts.items()}
        terms.update(
            bias=shift.expand(len(scores), -1), posterior=posterior[k:],
            deep=_center(scores), offset=parts["deep"][k:],
        )
        fit = {name: values[:p] for name, values in terms.items()}
        test = {name: values[p:] for name, values in terms.items()}
        # The delta terms use the same frozen archive prevalence for both gains.
        for mode, prefixes in (
            ("balance", ("bias",)), ("score", ("bias", "posterior")),
            ("pool", ("bias", "pool", "pair", "tree", "exact")),
            ("all", ("bias", "pool", "pair", "tree", "exact", "offset")),
            ("delta", ("bias", "pool", "pair", "tree", "exact", "offset", "delta")),
        ):
            output = fair._read((fit, test), y[probes], prefixes, args.penalty)
            yield tag + mode, output, cost


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, _plan)


def main() -> None:
    """Compare matched calibration controls on identical active rows."""
    parser = anchor.parser(tuple(SHARE))
    parser.set_defaults(selectors=["guided", "floor"])
    parser.add_argument("--limit", type=int, default=1024)
    parser.add_argument("--inner", choices=("deep", "wide", "low", "none"), default="wide")
    parser.add_argument("--gain", type=float, default=.5)
    parser.add_argument("--penalty", type=float, default=24.)
    args = parser.parse_args()
    if args.summary:
        fair.summarize(args.name, args.summary)
        return
    files = (Path(__file__), Path(fair.__file__), Path(__file__).with_name("study_selective_dual_share.py"))
    anchor.evaluate(args, MODES, _outputs, files)


if __name__ == "__main__":
    main()
