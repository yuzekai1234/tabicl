"""Can an internally calibrated omitted bank actually improve the raw transformer?

    RUNNER=study_selective_posterior GPUS=3,4,5,6,7 bash scripts/study_selective.sh a156_posterior \
        --profiles 1/4 1/2 --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs
    python scripts/study_selective_fair.py --name a156_posterior --summary st156_posterior

The inner predictor sees only U and is shared by all interventions. There
is no query supervision. Each cost counts all K, P, Q states and any outer
readout is fitted on P. The diagnostic shares predictions to isolate the
mechanism. Only standalone estimators are suitable for timing comparisons.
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
from _selective_posterior import OmittedPrior, align_prior, encode_prior
from tabicl._model._anchor_calibration import RetrievalCalibration
from tabicl._model._anchor_contrast import label_contrast, write_contrast
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows


# ---- Same U-only class scores, interventions on K, P and Q
WRITES = {
    "base": ("labels", 0., 0.), "soft": ("labels", .5, 0.), "strong": ("labels", 1., 0.),
    "anti": ("labels", 0., -.5), "both": ("labels", .5, -.5), "shuffled": ("shuffled", .5, -.5),
    "support": ("read", .5, 0.), "query": ("read", 0., .5), "align": ("read", .5, .5),
    "project": ("read", 1., 1.), "permute": ("permuted", .5, .5),
}
GROUPS = ("mixed", "score", "prob", "append", "scramble")
MODES = ("shallowprior",) + tuple(tag + suffix for tag in (*WRITES, *GROUPS) for suffix in ("raw", "only", "late"))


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
    prior = OmittedPrior.fit(source.x, source.y, c, seed, args.inner).read(target)
    yield "shallowprior", prior[k + p:], fair._cost(depth=len(dense_cost["calls"]))
    gen = torch.Generator(device=x.device).manual_seed(seed + 7)
    # K and P are permuted within themselves. Query predictions in the null
    # receive independent draws from the active rows, never another query.
    order = torch.cat((
        torch.randperm(k, generator=gen, device=x.device),
        k + torch.randperm(p, generator=gen, device=x.device),
        torch.randint(k, (len(query),), generator=gen, device=x.device),
    ))
    col = clf.model_.col_embedder
    width = col.feature_group_size if col.feature_group else 1
    model, amp = clf.model_.icl_predictor, clf.inference_config_.ICL_CONFIG.use_amp
    extra = next(a for tag, a in attribution._inputs(source, source.y, target, k, width, seed) if tag == "both")

    def encode(features: Tensor) -> tuple[Tensor, Tensor]:
        h = tiled_rows(clf.model_, target[None], y[ids][None], clf.inference_config_, args.encoder,
                       extra_groups=features)
        with torch.autocast(x.device.type, enabled=amp):
            labeled = model.prepare_repr_cache(h[:, :k].clone(), y[ids][None])[0]
        return labeled, h[0]

    def compare(tag: str, supports: Tensor, test: Tensor) -> Iterator[tuple]:
        def evaluate() -> Tensor:
            with torch.autocast(x.device.type, enabled=amp):
                return read_context(model, supports[None], test[None], c)[0] / clf.softmax_temperature

        scores, cost = ledger.measure(evaluate)
        yield tag + "raw", scores[p:], cost
        design = ({"deep": scores[:p], "prior": prior[k:k + p]}, {"deep": scores[p:], "prior": prior[k + p:]})
        yield tag + "only", fair._read(design, truth, ("prior",), args.penalty), cost
        yield tag + "late", visible.apply(scores), cost

    active, hidden = encode(extra)
    signals = {
        "labels": label_contrast(model, prior, k), "shuffled": label_contrast(model, prior[order], k),
        "read": align_prior(hidden, prior, k), "permuted": align_prior(hidden, prior[order], k),
    }
    for tag, (kind, a, b) in WRITES.items():
        support, test = write_contrast(active, hidden[k:], signals[kind], a, b)
        yield from compare(tag, support, test)
    for tag in GROUPS:
        z = prior[order] if tag == "scramble" else prior
        features = encode_prior(z, k, width, "mixed" if tag in ("append", "scramble") else tag)
        if tag == "append":
            features = torch.cat((extra, features), 2)
        labeled, h = encode(features)
        yield from compare(tag, labeled, h[k:])


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, attribution._plan)


def main() -> None:
    """Compare early and late use of an internally validated posterior."""
    parser = path.parser()
    parser.add_argument("--inner", choices=("deep", "wide", "low", "none"), default="wide")
    args = parser.parse_args()
    if args.summary:
        fair.summarize(args.name, args.summary)
        return
    files = (Path(__file__), Path(fair.__file__), Path(path.__file__), Path(__file__).with_name("_selective_posterior.py"))
    anchor.evaluate(args, MODES, _outputs, files)


if __name__ == "__main__":
    main()
