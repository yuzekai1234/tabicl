"""Is a learned reliability gate better than changing the fixed gain?

    RUNNER=study_selective_gate GPUS=5,6,7 bash scripts/study_selective.sh a178_coeff \
        --profiles 1/4 1/2 1/8 --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --grid
    RUNNER=study_selective_gate GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a178_test \
        --profiles 1/4 1/2 1/8 --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs \
        --weights a177_gate/192 a177_joint/192
    python scripts/study_selective_gate.py --name a178_test --summary st178_test

Match single-book lookups, class quotas and original K labels across arms.
Also switch the learned gate and joint early block adaptation independently.
One complete K+Q forward per intervention. Counting uses the actual copy
of the predictor that made the predictions.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import re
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
from _selective_posterior_gate import Evidence, PosteriorGate
from tabicl._model._anchor_posterior import OmittedPrior
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows


# ---- Prespecified geometric and learned controls
CHECKPOINTS = Path("/data/yzk/tableicl/checkpoints/rars")
TEACHER_SHA = "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"
BASE = {"base": (0., 0.), "fixed": (.5, .5)}
GRID = {
    "quarter": (.25, .25), "three": (.75, .75), "replace": (1., 1.),
    "smalladd": (.25, 0.), "add": (.5, 0.), "largeadd": (1., 0.),
    "shrink": (.5, .75), "retain": (.5, .25), "amplify": (.5, -.5),
    "quarterlift": (.25, -.25), "strong": (1., .5), "large": (1.5, 1.),
}


def _spec(value: str) -> tuple[str, Path]:
    if not re.fullmatch(r"[a-zA-Z0-9_-]+/[1-9][0-9]*", value):
        raise ValueError("Expected a named posterior gate snapshot and step")
    name, step = value.split("/")
    return name.replace("_", "") + "s" + step, CHECKPOINTS / name / f"step-{step}.ckpt"


def _read_weight(path: Path) -> tuple[PosteriorGate, dict, int]:
    data = torch.load(path, map_location="cpu", weights_only=True)
    status = data["selective"]
    if (status["mode"] != "posterior_gate" or status["teacher_sha256"] != TEACHER_SHA
            or path.name != f"step-{status['step']}.ckpt"):
        raise ValueError("Wrong teacher or student version")
    gate = PosteriorGate(**data["reader"]["config"])
    gate.load_state_dict(data["reader"]["state_dict"])
    state = {k.removeprefix("icl_predictor."): v for k, v in data["state_dict"].items()
             if k.startswith("icl_predictor.")}
    config = json.loads((path.parent / "experiment.json").read_text())
    return gate.eval().requires_grad_(False), state, int(config["anchor_adapt_blocks"])


def _heads(model, weights: dict, device: torch.device) -> dict:
    loaded = {}
    for name, (gate, state, depth) in weights.items():
        alternate = model
        if depth:
            alternate = deepcopy(model)
            alternate.load_state_dict(state)
            alternate.eval().requires_grad_(False)
        loaded[name] = (gate.to(device), alternate, depth)
    return loaded


def _fixed(evidence: Evidence, gain: float, subtract: float) -> Tensor:
    """The first coefficient writes the posterior; the second erases predictable scores."""
    return ((gain * evidence.observed - subtract * evidence.predicted) @ evidence.write)[0]


# ---- Training checkpoints have no access to these tasks
def _methods(
    loaded: dict, args: argparse.Namespace, clf, x: Tensor, y: Tensor, seed: int, ids: Tensor, probes: Tensor,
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
    inputs = attribution._inputs(source, source.y, target, k, width, seed)
    extra = next(a for tag, a in inputs if tag == "both")
    h = tiled_rows(
        clf.model_, target[None], y[ids][None], clf.inference_config_, args.encoder, extra_groups=extra,
    )[0]
    prior = OmittedPrior.fit(
        source.x, source.y, c, seed, args.inner, anchors=(target[:k], y[ids]), leave_one_out=True,
    )
    z = prior.read(target, k)
    corrected = z[k:] + logprior(y) - logprior(source.y)
    counts = torch.bincount(y.long(), minlength=c)
    evidence = Evidence.from_table(h, z, y[ids], counts)

    def output(tag: str, head, delta: Tensor, trace: anchor.DeepLedger) -> Iterator[tuple]:
        def run() -> Tensor:
            with torch.autocast(x.device.type, enabled=amp):
                active = head.prepare_repr_cache(h[None, :k].clone(), y[ids][None])[0]
                support, query = write_contrast(active, h[k:], delta, 1., 1.)
                return read_context(head, support[None], query[None], c)[0] / clf.softmax_temperature

        scores, cost = trace.measure(run)
        yield tag + "raw", scores, cost
        yield tag + "shift", scores + shift, cost
        yield tag + "dual", .75 * (scores + shift) + .25 * corrected, cost

    for tag, (gain, subtract) in (BASE | (GRID if args.grid else {})).items():
        yield from output(tag, model, _fixed(evidence, gain, subtract), ledger)
    for name, (gate, adapted, depth) in loaded.items():
        delta = gate(evidence)[0]
        yield from output(name + "gate", model, delta, ledger)
        if depth:
            alternate = anchor.DeepLedger(adapted)
            yield from output(name + "head", adapted, _fixed(evidence, .5, .5), alternate)
            yield from output(name + "joint", adapted, delta, alternate)
        coeff = gate.coefficients(evidence)[0]
        row = dict(
            name=name, seed=seed, k=k, n=n, indices=anchor._signature(ids), classes=c,
            active=coeff[:k].mean((0, 1)).tolist(), query=coeff[k:].mean((0, 1)).tolist(),
            spread=coeff[:k].std((0, 1)).tolist(), strength=float(delta[:k].norm() / h[:k].float().norm().clamp_min(.1)),
        )
        with (anchor.RESULTS / args.name / f"gain_{args.shard:02d}.jsonl").open("a") as fp:
            print(json.dumps(row), file=fp)


def main() -> None:
    """Evaluate the frozen alternatives using only production information."""
    parser = anchor.parser(tuple(SHARE))
    parser.set_defaults(selectors=["floor"])
    parser.add_argument("--limit", type=int, default=4096)
    parser.add_argument("--inner", choices=("deep", "wide", "low", "none"), default="wide")
    parser.add_argument("--grid", action="store_true")
    parser.add_argument("--weights", nargs="*", default=[])
    args = parser.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    specs = dict(_spec(x) for x in args.weights)
    if len(specs) != len(args.weights):
        raise ValueError("Duplicate checkpoint identifiers")
    weights = {key: _read_weight(p) for key, p in specs.items()}
    args.sha = {key: hashlib.sha256(p.read_bytes()).hexdigest() for key, p in specs.items()}
    tags = list(BASE) + (list(GRID) if args.grid else [])
    for name, (_, _, depth) in weights.items():
        tags.append(name + "gate")
        if depth:
            tags.extend((name + "head", name + "joint"))
    modes = tuple(name + part for name in tags for part in ("raw", "shift", "dual"))
    if not torch.cuda.is_available():
        raise ValueError("The real study requires A800")

    def outputs(options: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
        loaded = None

        def methods(*values: tuple) -> Iterator[tuple]:
            nonlocal loaded
            if loaded is None:
                loaded = _heads(values[1].model_.icl_predictor, weights, values[2].device)
            return _methods(loaded, *values)

        return fair._outputs(options, batch, trials, methods, _choose)

    files = (Path(__file__), Path(fair.__file__), Path(__file__).with_name("_selective_posterior_gate.py"))
    anchor.evaluate(args, modes, outputs, files)


if __name__ == "__main__":
    main()
