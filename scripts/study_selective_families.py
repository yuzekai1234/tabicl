"""Which evidence families are necessary for a one-book predictor?

    RUNNER=study_selective_families GPUS=4,5,6,7 bash scripts/study_selective.sh a181_parts \
        --profiles 1/4 1/8 1/2 --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs
    python scripts/study_selective_families.py --name a181_parts --summary st181_parts

All controls use the same K, omitted examples, teacher and held-out U labels.
Refit the readout on the restricted evidence before writing into hidden states.
Share the construction of the superset only for these quality ablations.
Do not infer timing from the shared forward or its intermediate outputs.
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
from study_selective_dual_share import SHARE
from study_selective_probe_free import _choose
from tabicl._model._anchor_calibration import Calibration, _center
from tabicl._model._anchor_contrast import write_contrast
from tabicl._model._anchor_exclusion import exclude_labels
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._anchor_posterior import OmittedPrior, Pullback
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows


# ---- Hold the U split, metric, order and tree fixed
SETS = {
    "all": ("pool", "pair", "exact", "tree"),
    "notree": ("pool", "pair", "exact"),
    "nometric": ("pair", "exact", "tree"),
    "noorder": ("pool", "exact", "tree"),
    "nokey": ("pool", "pair", "tree"),
    "ranks": ("pair", "exact"),
    "metric": ("pool", "exact"),
    "trees": ("tree",),
    "binned": ("tree", "exact"),
    "binsrank": ("tree", "pair"),
}
MODES = tuple("shallow" + name for name in SETS) + tuple(
    tag + name + part for tag in ("bare", "both") for name in SETS for part in ("only", "raw", "shift", "dual")
)


def _families(
    source: RankGroups, labels: Tensor, target: Tensor, seed: int, budget: str,
) -> Iterator[tuple[str, Tensor]]:
    """Fit one readout per subset, using only held-out U targets for all fits."""
    calibration = {}

    class RecordedPrior(OmittedPrior):
        @staticmethod
        def _design(index, offset: Tensor, tree, x: Tensor) -> dict:
            design = OmittedPrior._design(index, offset, tree, x)
            if calibration:
                raise ValueError("Expected exactly one set of validation terms during fit")
            calibration.update(design)
            return design

    k = len(labels)
    prior = RecordedPrior.fit(
        source.x, source.y, source.classes, seed, budget, anchors=(target[:k], labels), leave_one_out=True,
    )
    truth = source.y[prior.validation_ids]
    n = len(source.y) + k
    positions = torch.arange(n - k, n, device=target.device)
    evidence = exclude_labels(prior.index, positions, labels, prior.exclusion[1])
    query = OmittedPrior._design(prior.index, prior.offset, None, target[k:])
    terms = {name: torch.cat((v, query[name])) for name, v in evidence.items()}
    terms.update(prior.tree.terms(target))
    for name, keys in SETS.items():
        reader = prior.reader if name == "all" else Calibration.fit(calibration, truth, keys)
        if not all(any(t.startswith(key) for t in reader.names) for key in keys):
            raise ValueError("An evidence family was silently dropped")
        yield name, reader.apply(terms)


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
    signals = dict(_families(source, y[ids], target, seed, args.inner))
    bias = logprior(y) - logprior(source.y)
    for name, signal in signals.items():
        yield "shallow" + name, signal[k:] + bias, fair._cost(depth=len(dense_cost["calls"]))

    def predict(z: Tensor, test: Tensor) -> tuple[Tensor, dict]:
        def run() -> Tensor:
            with torch.autocast(x.device.type, enabled=amp):
                return read_context(model, z[None], test[None], c)[0] / clf.softmax_temperature
        return ledger.measure(run)

    for tag, inputs in (("bare", None), ("both", extra)):
        h = tiled_rows(
            clf.model_, target[None], y[ids][None], clf.inference_config_, args.encoder, extra_groups=inputs,
        )[0]
        with torch.autocast(x.device.type, enabled=amp):
            active = model.prepare_repr_cache(h[None, :k].clone(), y[ids][None])[0]
        base, base_cost = predict(active, h[k:])
        for name, features in signals.items():
            corrected = features[k:] + bias
            change = Pullback.fit(h[:k], features[:k]).message(h, features)
            scores, cost = predict(*write_contrast(active, h[k:], change, args.gain, args.gain))
            yield tag + name + "only", .75 * (base + shift) + .25 * corrected, base_cost
            yield tag + name + "raw", scores, cost
            yield tag + name + "shift", scores + shift, cost
            yield tag + name + "dual", .75 * (scores + shift) + .25 * corrected, cost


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
    """Compare independently refitted memory families on identical active rows."""
    parser = anchor.parser(tuple(SHARE))
    parser.set_defaults(selectors=["floor"])
    parser.add_argument("--limit", type=int, default=4096)
    parser.add_argument("--inner", choices=("deep", "wide", "low"), default="wide")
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
