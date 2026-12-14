"""Reuse one leave-one-out lookup for input groups and row displacement.

    RUNNER=study_selective_grouped GPUS=4,5,6,7 bash scripts/study_selective.sh a183_grouped \
        --profiles 1/4 1/2 --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs
    python scripts/study_selective_grouped.py --name a183_grouped --summary st183_grouped

A stored column group can be shared with the posterior estimator if both use
the same index. Keep the neural targets and the class logits used for the
pullback identical. Only compare quality on this shared diagnostic path.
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
from study_selective_channels import _evidence
from study_selective_dual_share import SHARE
from study_selective_probe_free import _choose
from tabicl._model._anchor_calibration import Calibration, _center
from tabicl._model._anchor_contrast import write_contrast
from tabicl._model._anchor_frequency import input_group
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._anchor_posterior import Pullback
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows


# ---- Shared raw evidence or calibrated channels
GROUPS = (
    "bare", "separate", "pair", "pool", "tree", "both", "vote", "score", "geometry", "leaves", "weighted", "stack",
)
MODES = tuple(tag + suffix for tag in GROUPS for suffix in ("base", "only", "raw", "shift", "dual"))


def _groups(
    reader: Calibration, terms: dict[str, Tensor], k: int, width: int, separate: Tensor,
) -> Iterator[tuple[str, Tensor | None]]:
    """Normalize all new inputs on K. Never use an empirical moment of Q."""
    def channels(*items: Tensor) -> Tensor:
        return input_group(torch.stack(items, dim=-1), k, width)

    def family(prefix: str) -> list[Tensor]:
        return [terms[t] for t in reader.names if t.startswith(prefix)]

    def weighted(prefixes: tuple[str, ...]) -> Tensor:
        ids = [j for j, t in enumerate(reader.names) if t.startswith(prefixes)]
        features = [terms[reader.names[i]] for i in ids]
        return torch.stack(features, dim=-1) @ reader.weights[ids]

    score = reader.apply(terms)
    pair, pool, tree = (channels(*family(t)) for t in ("pair", "pool", "tree"))
    exact = channels(*family("exact"))
    mixed = channels(score, score.softmax(1), _center(score.softmax(1).clamp_min(1e-6).log()))
    local = channels(terms["pool4"], terms["pair8"], terms["exact1"])
    voted = channels(terms["pool16"], terms["pair32"], family("tree")[-1])
    pieces = channels(weighted(("pool",)), weighted(("pair", "exact")), weighted(("tree",)))
    yield "bare", None
    yield "separate", separate
    yield "pair", pair
    yield "pool", pool
    yield "tree", tree
    yield "both", torch.cat((pair, exact), dim=2)
    yield "vote", voted
    yield "score", mixed
    yield "geometry", local
    yield "leaves", torch.cat((tree, pair), dim=2)
    yield "weighted", pieces
    yield "stack", torch.cat((separate, mixed), dim=2)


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
    reader, terms = _evidence(source, y[ids], target, seed, args.inner)
    scores = reader.apply(terms)
    corrected = scores[k:] + logprior(y) - logprior(source.y)

    def predict(z: Tensor, test: Tensor) -> tuple[Tensor, dict]:
        def run() -> Tensor:
            with torch.autocast(x.device.type, enabled=amp):
                return read_context(model, z[None], test[None], c)[0] / clf.softmax_temperature
        return ledger.measure(run)

    for name, inputs in _groups(reader, terms, k, width, extra):
        h = tiled_rows(
            clf.model_, target[None], y[ids][None], clf.inference_config_, args.encoder, extra_groups=inputs,
        )[0]
        with torch.autocast(x.device.type, enabled=amp):
            active = model.prepare_repr_cache(h[None, :k].clone(), y[ids][None])[0]
        base, base_cost = predict(active, h[k:])
        change = Pullback.fit(h[:k], scores[:k]).message(h, scores)
        output, cost = predict(*write_contrast(active, h[k:], change, args.gain, args.gain))
        yield name + "base", base, base_cost
        yield name + "only", .75 * (base + shift) + .25 * corrected, base_cost
        yield name + "raw", output, cost
        yield name + "shift", output + shift, cost
        yield name + "dual", .75 * (output + shift) + .25 * corrected, cost


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, _choose)


def main() -> None:
    """Share the posteriors and compare column inputs on identical active rows."""
    parser = anchor.parser(tuple(SHARE))
    parser.set_defaults(selectors=["floor"])
    parser.add_argument("--limit", type=int, default=4096)
    parser.add_argument("--inner", choices=("deep", "wide", "low"), default="wide")
    parser.add_argument("--gain", type=float, default=.5)
    args = parser.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    extra_files = ("study_selective_channels.py", "study_selective_dual_share.py", "study_selective_probe_free.py")
    files = (Path(__file__), Path(fair.__file__), *(Path(__file__).with_name(p) for p in extra_files))
    anchor.evaluate(args, MODES, _outputs, files)


if __name__ == "__main__":
    main()
