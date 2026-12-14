"""Write independent evidence scales before ICL instead of a single consensus.

    RUNNER=study_selective_channels GPUS=1,2 bash scripts/study_selective.sh a174_channels \
        --profiles 1/4 1/8 1/2 --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs
    python scripts/study_selective_channels.py --name a174_channels --summary st174_channels

All interventions share the same active IDs, neighbor sets, readout, and
original class labels. Compare unsupervised equal weighting across vote
scales with supervised weighting from the held-out part of U. Each write
maps to the original hidden width; no support rows or columns are added.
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


# ---- Same label memory, differently resolved logits
FAMILIES = ("pool", "pair", "exact", "tree")
ARMS = ("flat", "pooled", "ordered", "leaves", "equal", "shared", "families", "coeff", "multi", "total", "residual")
MODES = ("base", "fixed", "only", "shallow") + tuple(
    name + variant + suffix for name in ARMS for variant in ("", "norm") for suffix in ("raw", "shift", "dual")
)


def _evidence(source: RankGroups, labels: Tensor, target: Tensor, seed: int, budget: str) -> tuple[Calibration, dict]:
    k = len(labels)
    prior = OmittedPrior.fit(
        source.x, source.y, source.classes, seed, budget, anchors=(target[:k], labels), leave_one_out=True,
    )
    # K may use all other labels. Scores of the tree and its definition
    # still use U minus the fixed, held-out calibration examples alone.
    n = len(source.y) + k
    positions = torch.arange(n - k, n, device=target.device)
    evidence = exclude_labels(prior.index, positions, labels, prior.exclusion[1])
    query = prior._design(prior.index, prior.offset, None, target[k:])
    terms = {name: torch.cat((v, query[name])) for name, v in evidence.items()}
    if prior.tree is not None:
        terms.update(prior.tree.terms(target))
    return prior.reader, terms


def _channels(reader: Calibration, terms: dict, k: int) -> Iterator[tuple[str, Tensor]]:
    """Use one fixed preconditioning scale per channel across all classes."""
    names = reader.names
    weighted, normalized, families = [], [], []
    values = torch.stack([terms[name] for name in names], dim=-1)
    signal = values @ reader.weights
    yield "flat", signal
    for group in FAMILIES:
        ids = [i for i, name in enumerate(names) if name.startswith(group)]
        if not ids:
            raise ValueError("Missing channel family")
        x = values[:, :, ids]
        a = x * reader.weights[ids]
        weighted.append(a)
        families.append(a.sum(2))
        centered = x[:k] - x[:k].mean(0)
        normalized.append(x / centered.square().mean((0, 1)).clamp_min(.01).sqrt())
    yield "pooled", normalized[0].flatten(1)
    yield "ordered", torch.cat(normalized[1:3], dim=2).flatten(1)
    yield "leaves", normalized[3].flatten(1)
    yield "equal", torch.stack([z.mean(2) for z in normalized], -1).mean(2)
    yield "shared", torch.cat(normalized, dim=2).flatten(1)
    yield "families", torch.cat(families, dim=1)
    yield "coeff", torch.cat(weighted, dim=2).flatten(1)
    yield "multi", torch.cat((signal, *families), dim=1)
    yield "total", torch.cat((signal, *[a.mean(2) for a in normalized]), dim=1)
    # Keep the mean posterior, plus the parts each family contributes
    # beyond its linear projection onto the final score on K.
    other = torch.cat(families, dim=1)
    z = signal - signal[:k].mean(0)
    t = other - other[:k].mean(0)
    gram = z[:k].T @ z[:k]
    gram.diagonal().add_(gram.diagonal().mean().clamp_min(.1) * 1e-3)
    fit = torch.linalg.solve_ex(gram, z[:k].T @ t[:k]).result
    yield "residual", torch.cat((signal, t - z @ fit), dim=1)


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
    yield "fixed", base + shift, base_cost
    reader, terms = _evidence(source, y[ids], target, seed, args.inner)
    prior = reader.apply(terms)
    corrected = prior[k:] + logprior(y) - logprior(source.y)
    yield "only", .75 * (base + shift) + .25 * corrected, base_cost
    yield "shallow", corrected, fair._cost(depth=len(dense_cost["calls"]))
    reference = None
    for tag, features in _channels(reader, terms, k):
        change = Pullback.fit(h[:k], features[:k]).message(h, features)
        magnitude = torch.linalg.vector_norm(change[:k]).clamp_min(1e-6)
        if reference is None:
            reference = magnitude
        for variant, scale in (("", args.gain), ("norm", args.gain * reference / magnitude)):
            delta = change * scale
            scores, cost = predict(*write_contrast(active, h[k:], delta, 1., 1.))
            yield tag + variant + "raw", scores, cost
            yield tag + variant + "shift", scores + shift, cost
            yield tag + variant + "dual", .75 * (scores + shift) + .25 * corrected, cost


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
    """Compare evidence channels on identical active rows."""
    parser = anchor.parser(tuple(SHARE))
    parser.set_defaults(selectors=["guided", "floor"])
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
