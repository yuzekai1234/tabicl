"""Do rank addresses transmit a spurious within-key label signal?

    RUNNER=study_selective_tied_address GPUS=0,1,2,3 bash scripts/study_selective.sh a187_address \
        --profiles 1/4 1/2 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
    python scripts/study_selective_tied_address.py --name a187_address --summary st187_address

The shuffles are causal diagnostics only. They can re-introduce dependence
on a row's own label. The disjoint and group-excluded arms are deployable.
All arms share a fixed one-bank posterior for row writes and output blending.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
import study_selective_attribution as attribution
import study_selective_fair as fair
from _selective_tied_address import excluded, within_key
from study_selective_loo import POINTS, _choose, _view
from tabicl._model._anchor_calibration import _center
from tabicl._model._anchor_contrast import write_contrast
from tabicl._model._anchor_frequency import input_group
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._anchor_exclusion import rank_without_self
from tabicl._model._anchor_index import WindowIndex
from tabicl._model._anchor_posterior import OmittedPrior, Pullback
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows


# ---- Different rank inputs, identical posterior and active IDs
GROUPS = (
    "bare", "separate", "pair", "perm", "single", "reorder", "mask", "disjoint", "gate", "maskkey",
)
MODES = tuple(tag + suffix for tag in GROUPS for suffix in ("base", "only", "raw", "shift", "dual"))


def _groups(
    args: argparse.Namespace,
    prior: OmittedPrior,
    source: RankGroups,
    target: Tensor,
    labels: Tensor,
    ids: Tensor,
    width: int,
    seed: int,
    original: Tensor,
) -> Iterator[tuple[str, Tensor | None]]:
    index = prior.index.windows
    k, c = len(labels), source.classes
    hot = torch.nn.functional.one_hot(labels.long(), c).float()
    pair = torch.cat((rank_without_self(index, target[:k], hot), index.logits(target[k:])))
    single, masked, keys, size = excluded(index, target, labels)
    perm = within_key(keys, seed)
    disjoint = WindowIndex.build(source.x, source.y, c, index.columns).logits(target)
    classes = c if c > 2 else 1
    # Compare two rows at the same coordinates with different true labels.
    shared = size > 1
    wrong = (labels[perm] != labels)
    gap = (pair[:k, :, 0].gather(1, labels.long()[:, None]) -
           pair[perm, :, 0].gather(1, labels.long()[:, None])).flatten()
    record = dict(
        seed=seed, n=len(source.x) + k, k=k, indices=anchor._signature(ids), rank_hash=anchor._signature(keys),
        columns=index.columns, collision=float(shared.float().mean()), switched=int(wrong.sum()),
        inside_delta=float((wrong * gap).sum() / wrong.sum().clamp_min(1)),
    )
    with (anchor.RESULTS / args.name / f"ties_{args.shard:02d}.jsonl").open("a") as fp:
        print(json.dumps(record), file=fp)

    def group(values: Tensor) -> Tensor:
        return input_group(values, k, width)

    yield "bare", None
    yield "separate", original
    yield "pair", group(pair)
    yield "perm", group(torch.cat((pair[perm], pair[k:])))
    yield "single", group(single)
    yield "reorder", group(torch.cat((single[perm], single[k:])))
    yield "mask", group(masked)
    yield "disjoint", group(disjoint)
    # Decide using the support collision rate alone.
    yield "gate", group(masked if shared.float().mean() >= .01 else pair)
    yield "maskkey", torch.cat((group(masked), original[:, :, classes:]), dim=2)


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
    prior = OmittedPrior.fit(
        source.x, source.y, c, seed, args.inner, anchors=(target[:k], y[ids]), leave_one_out=True,
    )
    scores = prior.read(target, k)
    corrected = scores[k:] + logprior(y) - logprior(source.y)

    def predict(z: Tensor, test: Tensor) -> tuple[Tensor, dict]:
        def run() -> Tensor:
            with torch.autocast(x.device.type, enabled=amp):
                return read_context(model, z[None], test[None], c)[0] / clf.softmax_temperature
        return ledger.measure(run)

    for name, inputs in _groups(args, prior, source, target, y[ids], ids, width, seed, extra):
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
    return fair._outputs(args, batch, trials, _methods, _choose, _view)


def main() -> None:
    """Measure the role of tied targets in the input encoder."""
    parser = anchor.parser(POINTS)
    parser.set_defaults(selectors=["sample"], encoder="first")
    parser.add_argument("--limit", type=int, default=4096)
    parser.add_argument("--inner", choices=("deep", "wide", "low"), default="wide")
    parser.add_argument("--gain", type=float, default=.5)
    args = parser.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    extra_files = ("_selective_tied_address.py", "study_selective_loo.py")
    files = (Path(__file__), Path(fair.__file__), *(Path(__file__).with_name(p) for p in extra_files))
    anchor.evaluate(args, MODES, _outputs, files)


if __name__ == "__main__":
    main()
