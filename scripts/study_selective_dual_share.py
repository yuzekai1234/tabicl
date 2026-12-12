"""Match the active budget while reserving labels for the omitted posterior.

    RUNNER=study_selective_dual_share GPUS=3,4,5,6,7 bash scripts/study_selective.sh a158_roles \
        --profiles 1/4 1/2 1/8 --sample_seeds 17 71 209 --selectors floor half most guided \
        --encoder first --balance_jobs
    python scripts/study_selective_dual_share.py --name a158_roles --summary st158_roles

Reserve a random portion of otherwise eligible omitted rows before class
floor exchanges. These rows still enter the omitted prior. Compare the raw
posterior intervention and a two-parameter probe readout with the full late
memory. Each fit has no access to labels of the production queries.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import json
from pathlib import Path

import pandas as pd
import torch
from torch import Tensor

import study_selective_anchor as anchor
import study_selective_attribution as attribution
import study_selective_fair as fair
import study_selective_path as path
from _selective_posterior import OmittedPrior, align_prior
from tabicl._model._anchor_calibration import RetrievalCalibration, _center
from tabicl._model._anchor_contrast import write_contrast
from tabicl._model._anchor_floor import class_floor
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._anchor_memory import _complement
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows


# ---- Class floor on a subsample of eligible replacement rows
SHARE = {"floor": 0., "half": .5, "most": .875, "guided": 1.}
MODES = ("shallowprior",) + tuple(tag + end for tag in ("base", "align") for end in (
    "raw", "temp", "prevalence", "only", "balance", "local", "late",
))


def _plan(
    x: Tensor, y: Tensor, c: int, k: int, seed: int, limit: int, selection: str,
) -> tuple[Tensor, Tensor]:
    plan = AnchorPlan.build(x, y, c, k, seed, limit, "guided")
    if selection == "guided":
        return plan.ids, plan.probes
    omitted = _complement(torch.cat((plan.ids, plan.probes))[None], len(y))[0]
    gen = torch.Generator(device=x.device).manual_seed(seed + 991)
    perm = torch.randperm(len(omitted), device=x.device, generator=gen)
    lock = omitted[perm[:int(SHARE[selection] * len(omitted))]]
    reserved = torch.cat((plan.probes, lock))
    ids = class_floor(y, plan.ids, reserved, c, seed, 2048)
    return ids, plan.probes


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
    posterior = OmittedPrior.fit(source.x, source.y, c, seed, args.inner)
    prior = posterior.read(target)
    yield "shallowprior", prior[k + p:], fair._cost(depth=len(dense_cost["calls"]))

    def count(labels: Tensor) -> Tensor:
        return torch.bincount(labels.long(), minlength=c)

    active_count, omitted_count = count(y[ids]), count(source.y)
    complete = active_count + omitted_count
    bias = _center((complete + 1.).log() - (active_count + 1.).log())
    rows = dict(
        seed=seed, n=n, k=k, p=p, c=c, indices=anchor._signature(ids), fold=anchor._signature(probes),
        active=active_count.tolist(), omitted=omitted_count.tolist(), fit=count(source.y[posterior.fit_ids]).tolist(),
    )
    with (anchor.RESULTS / args.name / f"roles_{args.shard:02d}.jsonl").open("a") as fp:
        print(json.dumps(rows), file=fp)
    col = clf.model_.col_embedder
    width = col.feature_group_size if col.feature_group else 1
    model, amp = clf.model_.icl_predictor, clf.inference_config_.ICL_CONFIG.use_amp
    extra = next(a for tag, a in attribution._inputs(source, source.y, target, k, width, seed) if tag == "both")
    h = tiled_rows(clf.model_, target[None], y[ids][None], clf.inference_config_, args.encoder, extra_groups=extra)[0]
    with torch.autocast(x.device.type, enabled=amp):
        active = model.prepare_repr_cache(h[None, :k].clone(), y[ids][None])[0]
    change = align_prior(h, prior, k)
    for name, gain in (("base", 0.), ("align", .5)):
        z, test = write_contrast(active, h[k:], change, gain, gain)

        def run() -> Tensor:
            with torch.autocast(x.device.type, enabled=amp):
                return read_context(model, z[None], test[None], c)[0] / clf.softmax_temperature

        scores, cost = ledger.measure(run)
        yield name + "raw", scores[p:], cost
        basis = visible.basis(scores)
        for d, values in zip(basis, (prior[k:k + p], prior[k + p:])):
            d.update(omitted=values, bias=bias.expand(len(values), -1))
        for tag, prefixes in (("temp", ("empty",)), ("prevalence", ("bias",)), ("only", ("omitted",)),
                              ("balance", ("bias", "omitted")), ("local", path.LOCAL), ("late", path.ALL)):
            yield name + tag, fair._read(basis, truth, prefixes, args.penalty), cost


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, _plan)


def _audit(name: str, out: str) -> None:
    """Join actual counts by active and calibration IDs, checking every class independently."""
    files = (anchor.RESULTS / name).glob("roles_*.jsonl")
    data = [json.loads(line) for f in files for line in f.read_text().splitlines()]
    rows = []
    for record in data:
        if sum(record["active"]) != record["k"] or sum(record["omitted"]) + record["k"] + record["p"] != record["n"]:
            raise ValueError("Incorrect role counts")
        for i, (a, u, b) in enumerate(zip(record["active"], record["omitted"], record["fit"])):
            if b > u:
                raise ValueError("Inner estimation rows must be in U")
            rows.append(dict(indices=record["indices"], fold=record["fold"], label=i, active=a, omitted=u, fit=b))
    costs = pd.read_csv(anchor.RESULTS / out / "costs.csv")
    arms = costs[costs.strategy.str.endswith("_shallowprior")]
    if len(arms) != len(data):
        raise ValueError("Missing per-trial counts")
    counts = pd.DataFrame(rows).drop_duplicates()
    if counts.duplicated(["indices", "fold", "label"]).any():
        raise ValueError("Inconsistent labels for a fixed allocation")
    result = arms.merge(counts, on=["indices", "fold"], how="left")
    if result[["active", "omitted", "fit"]].isna().any().any():
        raise ValueError("Unmatched support identities")
    result.to_csv(anchor.RESULTS / out / "roles.csv", index=False, mode="x")


def main() -> None:
    """Run or audit the complete class-role grid."""
    parser = anchor.parser(tuple(SHARE))
    parser.set_defaults(selectors=list(SHARE))
    parser.add_argument("--limit", type=int, default=4096)
    parser.add_argument("--penalty", type=float, default=24.)
    parser.add_argument("--adapt", type=int, default=16)
    parser.add_argument("--representation", choices=("hybrid", "normal"), default="hybrid")
    parser.add_argument("--budget", choices=("deep", "wide"), default="deep")
    parser.add_argument("--inner", choices=("deep", "wide", "low", "none"), default="wide")
    args = parser.parse_args()
    if args.summary:
        fair.summarize(args.name, args.summary)
        _audit(args.name, args.summary)
        return
    files = (Path(__file__), Path(fair.__file__), Path(path.__file__), Path(__file__).with_name("_selective_posterior.py"))
    anchor.evaluate(args, MODES, _outputs, files)


if __name__ == "__main__":
    main()
