"""Remove every extra neural probe. Read all non-active examples before ICL.

    RUNNER=study_selective_probe_free GPUS=0,1,2 bash scripts/study_selective.sh a160_noprobe \
        --profiles 1/4 1/8 1/2 --sample_seeds 17 71 209 --selectors guided half floor \
        --encoder first --balance_jobs
    python scripts/study_selective_anchor.py --name a160_noprobe --summary st160_noprobe

The K IDs are identical to the earlier dual-role experiment. The whole
complement (including previously reserved P rows) now belongs to the input
bank, which uses only a shallow internal split for calibration. The neural
network receives exactly K+Q examples. The raw arm has no output stacking.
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
from study_selective_dual_share import SHARE, _plan
from _selective_posterior import OmittedPrior
from _selective_pullback import Pullback, coordinates
from tabicl._model._anchor_calibration import _center
from tabicl._model._anchor_contrast import write_contrast
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows


# ---- Unchanged K, no outer probes or calibration
ARMS = ("base", "align", "nocol", "lift", "shuffled")
SUFFIXES = ("raw", "shift", "half", "blend", "dual")
MODES = ("subset",) + tuple(tag + end for tag in ARMS for end in SUFFIXES)


def _choose(
    x: Tensor, y: Tensor, c: int, k: int, seed: int, limit: int, selection: str,
) -> tuple[Tensor, Tensor]:
    ids, previous = _plan(x, y, c, k, seed, limit, selection)
    return ids, previous[:0]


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
    fitted = OmittedPrior.fit(source.x, source.y, c, seed, args.inner)
    prior = fitted.read(target)
    gen = torch.Generator(device=x.device).manual_seed(seed + 17)
    # Wrong-address null. Use only K codes even for Q under the null.
    wrong = torch.cat((torch.randperm(k, device=x.device, generator=gen),
                       torch.randint(k, (len(query),), device=x.device, generator=gen)))

    def logprior(values: Tensor) -> Tensor:
        return _center((torch.bincount(values.long(), minlength=c) + 1.).log())

    shift = logprior(y) - logprior(y[ids])
    corrected = prior[k:] + logprior(y) - logprior(source.y[fitted.fit_ids])
    col = clf.model_.col_embedder
    width = col.feature_group_size if col.feature_group else 1
    model, amp = clf.model_.icl_predictor, clf.inference_config_.ICL_CONFIG.use_amp
    extra = next(a for tag, a in attribution._inputs(source, source.y, target, k, width, seed) if tag == "both")

    def encode(features: Tensor | None) -> tuple[Tensor, Tensor]:
        h = tiled_rows(clf.model_, target[None], y[ids][None], clf.inference_config_, args.encoder,
                       extra_groups=features)[0]
        with torch.autocast(x.device.type, enabled=amp):
            active = model.prepare_repr_cache(h[None, :k].clone(), y[ids][None])[0]
        return active, h

    def predict(z: Tensor, test: Tensor) -> tuple[Tensor, dict]:
        def run() -> Tensor:
            with torch.autocast(x.device.type, enabled=amp):
                return read_context(model, z[None], test[None], c)[0] / clf.softmax_temperature
        return ledger.measure(run)

    raw, hidden = encode(None)
    subset, cost = predict(raw, hidden[k:])
    yield "subset", subset, cost
    active, augmented = encode(extra)
    for tag in ARMS:
        z, h = (raw, hidden) if tag == "nocol" else (active, augmented)
        values = coordinates(prior[wrong] if tag == "shuffled" else prior, args.transform)
        fit = Pullback.fit(h[:k], values[:k], args.ridge, args.inverse, args.metric)
        message = fit.message(h, values, "lift" if tag == "lift" else "residual")
        gain = 0. if tag == "base" else args.gain
        scores, cost = predict(*write_contrast(z, h[k:], message, gain, gain))
        yield tag + "raw", scores, cost
        yield tag + "shift", scores + shift, cost
        yield tag + "half", scores + .5 * shift, cost
        # Fixed blends are output-level controls only. Even for the
        # shuffled-write null they see the true matched prior.
        yield tag + "blend", .75 * scores + .25 * prior[k:], cost
        yield tag + "dual", .75 * (scores + shift) + .25 * corrected, cost


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, _choose)


def main() -> None:
    """Score real-row single-context treatments without neural probe updates."""
    parser = anchor.parser(tuple(SHARE))
    parser.set_defaults(selectors=["floor", "guided"])
    parser.add_argument("--limit", type=int, default=4096)
    parser.add_argument("--inner", choices=("deep", "wide", "low", "none"), default="wide")
    parser.add_argument("--ridge", type=float, default=1.)
    parser.add_argument("--inverse", type=float, default=.1)
    parser.add_argument("--gain", type=float, default=.5)
    parser.add_argument("--transform", choices=("log", "prob", "root", "smooth", "clip"), default="log")
    parser.add_argument("--metric", choices=("identity", "covariance", "inverse", "diagonal"), default="identity")
    args = parser.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    extra_files = ("study_selective_dual_share.py", "_selective_posterior.py", "_selective_pullback.py")
    files = (Path(__file__), Path(fair.__file__), *(Path(__file__).with_name(p) for p in extra_files))
    anchor.evaluate(args, MODES, _outputs, files)


if __name__ == "__main__":
    main()
