"""Trade some real keys for calibration queries at strictly fixed row-state cost.

    RUNNER=study_selective_budget_blend GPUS=0 bash scripts/study_selective.sh a235_blend \
        --profiles 1/4 1/2 1/8 --sample_seeds 17 71 209 --balance_jobs
    python scripts/study_selective_budget_blend.py --name a235_blend --summary st235_blend

The original quarter-budget reader uses no probes. Here the common pool
is a union of A stratified supports plus P reserved rows drawn before
selection. The matched reference promotes those same P to real keys.
The probe model never builds a second neural context for the external Q.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import itertools
import json
import math
from pathlib import Path

import torch
from torch import Tensor

import eval_clf as bench
import study_selective_anchor as anchor
import study_selective_evidence as setup
from _selective_budget_blend import _mix, _split, _subset
from study_selective_loo import _view
from tabicl.selective import AnchorClassifier


# ---- A plus P is always the same ordered pool of K real rows
RULES = ("weight", "temp", "both", "bias", "vary", "weak", "strong", "permute")
MODES = ("merged", "fixed", *RULES)


@torch.no_grad()
def _predictions(
    clf, x: Tensor, y: Tensor, ids: Tensor, probes: Tensor, ledger: anchor.DeepLedger, seed: int,
) -> Iterator[tuple]:
    n, p = len(y), len(probes)
    query = x[n:]
    for merged in (True, False):
        keys = torch.cat((ids, probes)).sort().values if merged else ids
        held = probes[:0] if merged else probes
        rows, plan = _subset(n, keys, held)
        model = AnchorClassifier.from_budget(anchor.OFFICIAL, len(keys), sample_seed=seed, device="cuda:0")
        model._fit_view(clf, "first", x[rows], y[rows], plan)
        target = torch.cat((x[held], query))
        (raw, prior), cost = ledger.measure(lambda: model._forward(target))
        adjusted = raw + model.shift_
        base = model._correct(target, raw, prior)
        if merged:
            yield "merged", base, keys, held, cost, []
            continue
        yield "fixed", base[p:], keys, held, cost, []
        for rule in RULES:
            labels = y[probes]
            recipe = rule
            penalty = 16.
            if rule in ("weak", "strong", "permute"):
                recipe = "both"
                penalty = {"weak": 2., "strong": 128., "permute": 16.}[rule]
            if rule == "permute":
                gen = torch.Generator(device=y.device).manual_seed(seed + 423)
                labels = labels[torch.randperm(p, generator=gen, device=y.device)]
            prediction, coefficients = _mix(adjusted, prior, labels, recipe, penalty)
            yield rule, prediction, keys, held, cost, coefficients.tolist()


@torch.no_grad()
def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    clf, x, y, order = _view(batch, args.seed, True)
    name, split = batch[:2]
    base = setup._base(batch, clf.n_classes_)
    n, q = len(y), len(x) - len(y)
    ledger = anchor.DeepLedger(clf.model_.icl_predictor)
    with anchor._path(args).open("a") as fp:
        if args.sample_seeds[0] in trials:
            teacher, full = ledger.measure(lambda: setup._predict(clf, x, y, args.encoder))
            meta = setup._meta(base)
            anchor._trace(fp, meta, full, anchor._signature(torch.arange(n)), dict(probes=0, role="dense"))
            yield meta, teacher.softmax(1).cpu().numpy()[:, order], clf.classes_
        for profile, trial in itertools.product(args.profiles, trials):
            seed = bench._seed(name, split, trial)
            k = math.ceil(n / int(profile.split("/")[1]))
            ids, probes = _split(x[:n], y, clf.n_classes_, seed, k, args.divisor, args.limit)
            pool = torch.cat((ids, probes)).sort().values
            signature = anchor._signature(pool)
            for tag, result, keys, held, costs, weights in _predictions(clf, x, y, ids, probes, ledger, seed):
                meta = setup._stats(base, trial, profile, keys[None], y, x.new_ones(q, 1))
                meta.update(strategy="sample_" + tag, policy="single")
                detail = dict(
                    probes=len(held), role="anchor", selection=k, keys=anchor._signature(keys),
                    held=anchor._signature(held), coefficients=weights,
                )
                anchor._trace(fp, meta, costs, signature, detail)
                yield meta, result.softmax(1).cpu().numpy()[:, order], clf.classes_
            print(name, profile, trial, flush=True)


# ---- The ordinary ledger verifies every layer against its declared K and P
def _verify(record: dict, n: int, q: int, k: int) -> dict:
    data = anchor._verify(record, n, q, k)
    p = int(record["probes"])
    expected = n if record["role"] == "dense" else math.ceil(n / int(record["profile"].split("/")[1]))
    if k + p != expected or (record["strategy"] == "sample_merged" and p):
        raise ValueError("Calibration rows outside the nominal state budget")
    if record["role"] != "dense" and (record["strategy"] == "sample_merged") != (record["keys"] == record["indices"]):
        raise ValueError("Unexpected active set identity")
    return data | dict(states=k + p, charged_support_updates=data["updates"] + data["calibration_updates"])


def main() -> None:
    """Measure a single registered pool allocation per run."""
    parser = anchor.parser(("sample",))
    parser.set_defaults(encoder="first", selectors=["sample"])
    parser.add_argument("--divisor", type=int, default=8, help="Use floor(K / divisor) queries for calibration")
    parser.add_argument("--limit", type=int, default=1024, help="Maximum calibration queries, counted inside K")
    args = parser.parse_args()
    if args.summary:
        checks = {}
        for file in (anchor.RESULTS / args.name).glob("trace_*.jsonl"):
            for line in file.read_text().splitlines():
                r = json.loads(line)
                if r["role"] != "dense" and r["probes"]:
                    key = tuple(r[t] for t in ("dataset", "split", "trial", "profile"))
                    current = r["keys"], r["held"]
                    if checks.setdefault(key, current) != current:
                        raise ValueError("Different calibration partitions in one paired comparison")
        anchor.summarize(args.name, args.summary, _verify)
        return
    if (args.encoder != "first" or args.divisor < 2 or args.limit < 1
            or any(p not in ("1/2", "1/4", "1/8") for p in args.profiles)):
        parser.error("Use the standard protected encoder with positive calibration size")
    names = ("_selective_budget_blend.py", "study_selective_loo.py")
    files = (Path(__file__), *(Path(__file__).with_name(name) for name in names))
    anchor.evaluate(args, MODES, _outputs, files)


if __name__ == "__main__":
    main()
