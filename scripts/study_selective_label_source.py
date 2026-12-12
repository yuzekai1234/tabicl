"""Which labels supply the gain at a fixed active budget?

    RUNNER=study_selective_label_source GPUS=3,4,5,6,7 bash scripts/study_selective.sh a172_source \
        --profiles 1/4 1/2 1/8 --sample_seeds 17 71 209 --selectors guided floor --encoder first --balance_jobs
    python scripts/study_selective_label_source.py --name a172_source --summary st172_source

Condition on the same selection, preprocessing, K labels, and global prior.
Then remove U labels from the posterior, or permute them before fitting all
components. The K-only control trains two complementary half-size readers
to exclude the receiving row's own label. An equally sized U control checks
coverage at the same shallow fit size. The full model sees no test labels.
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
from tabicl._model._anchor_calibration import _center
from tabicl._model._anchor_contrast import write_contrast
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._anchor_memory import _complement
from tabicl._model._anchor_posterior import OmittedPrior, Pullback
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows


# ---- Shallow controls trained at a fixed per-fold size
COMBINATIONS = {
    "none": ("active", "size", "omitted", "both", "wrong"),
    "true": ("active", "size", "omitted", "both", "wrong"),
    "null": ("wrong", "both"),
}
MODES = tuple(
    key + suffix
    for key, fields in COMBINATIONS.items()
    for suffix in ("base", "fixed", *(field + part for field in fields for part in ("raw", "shift", "dual", "only")))
) + tuple("shallow" + name for name in COMBINATIONS["true"])


def _matched(
    target: Tensor, labels: Tensor, source: RankGroups, seed: int, inner: str,
) -> tuple[Tensor, Tensor]:
    """Match shallow training size and count of fits per group."""
    k = len(labels)
    gen = torch.Generator(device=target.device).manual_seed(seed + 143)
    halves = torch.randperm(k, generator=gen, device=target.device).tensor_split(2)
    bank = torch.randperm(len(source.y), generator=gen, device=target.device)
    groups = []
    for population in ("active", "size"):
        joint = []
        supports = target.new_empty((k, source.classes))
        for h, (inside, outside) in enumerate((halves, halves[::-1])):
            x, y = target[inside], labels[inside]
            if population == "size":
                index = bank[:len(inside)] if not h else bank[-len(inside):]
                x, y = source.x[index], source.y[index]
            prior = OmittedPrior.fit(x, y, source.classes, seed + h, inner)
            values = prior.read(torch.cat((target[outside], target[k:])))
            supports[outside] = values[:len(outside)]
            joint.append(values[len(outside):])
        groups.append(torch.cat((supports, torch.stack(joint).mean(0))))
    return groups[0], groups[1]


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
    complement = _complement(ids[None], n)[0]
    gen = torch.Generator(device=bank.device).manual_seed(seed + 953)
    permuted = y.clone()
    permuted[complement] = source.y[torch.randperm(len(complement), device=y.device, generator=gen)]
    corrupted = RankGroups.fit(bank, permuted, c, ids, probes, seed, pairs=False)
    if not torch.equal(source.x, corrupted.x) or not torch.equal(permuted[ids], y[ids]):
        raise ValueError("Expected only U labels to have changed")

    def evidence(bank: RankGroups, cross: bool) -> Tensor:
        anchors = (target[:k], y[ids]) if cross else None
        prior = OmittedPrior.fit(bank.x, bank.y, c, seed, args.inner, anchors=anchors)
        return prior.read(target, k)

    active, size = _matched(target, y[ids], source, seed, args.inner)
    post = dict(
        active=active, size=size, omitted=evidence(source, False),
        both=evidence(source, True), wrong=evidence(corrupted, True),
    )
    empty = fair._cost(depth=len(dense_cost["calls"]))
    for name, values in post.items():
        yield "shallow" + name, values[k:], empty

    def predict(z: Tensor, test: Tensor) -> tuple[Tensor, dict]:
        def run() -> Tensor:
            with torch.autocast(x.device.type, enabled=amp):
                return read_context(model, z[None], test[None], c)[0] / clf.softmax_temperature
        return ledger.measure(run)

    for name, archive in (("none", None), ("true", source), ("null", corrupted)):
        extra = None
        if archive is not None:
            inputs = attribution._inputs(archive, archive.y, target, k, width, seed)
            extra = next(a for tag, a in inputs if tag == "both")
        h = tiled_rows(
            clf.model_, target[None], y[ids][None], clf.inference_config_, args.encoder, extra_groups=extra,
        )[0]
        with torch.autocast(x.device.type, enabled=amp):
            support = model.prepare_repr_cache(h[None, :k].clone(), y[ids][None])[0]
        base, base_cost = predict(support, h[k:])
        yield name + "base", base, base_cost
        yield name + "fixed", base + shift, base_cost
        for source_id in COMBINATIONS[name]:
            prior = post[source_id]
            change = Pullback.fit(h[:k], prior[:k]).message(h, prior)
            scores, cost = predict(*write_contrast(support, h[k:], change, args.gain, args.gain))
            prefix = name + source_id
            yield prefix + "raw", scores, cost
            yield prefix + "shift", scores + shift, cost
            yield prefix + "dual", .75 * (scores + shift) + .25 * prior[k:], cost
            yield prefix + "only", .75 * (base + shift) + .25 * prior[k:], base_cost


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
    """Compare support-label sources on identical active rows."""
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
