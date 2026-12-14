"""Evaluate learned sparse anchor adapters against the same K real rows.

On A800 use both trace and score checks:
    RUNNER=study_selective_adapter GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a86_test \
        --models a85_pilot/256 a86_joint/256 --selectors sample --profiles 1/2 1/4 --balance_jobs
    python scripts/study_selective_anchor.py --name a86_test --summary st86_test

Keep encoder weights frozen. Optional early ICL adaptation is tested both
with and without messages, isolating the incremental effect of omitted data.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import hashlib
from pathlib import Path
import re

import torch
from torch import Tensor

import study_selective_anchor as anchor
from tabicl._model._anchor_adapter import AnchorAdapter
from tabicl._model._selective import read_context
from tabicl._model.learning import ICLearning
from tabicl._model.tabicl import TabICL


# ---- Validate snapshots
MODES = ("all", "shuffle", "global", "count", "features", "labels")
BASES = ("global", "global_pool", "delta")


def _parse(model: str) -> tuple[str, Path]:
    if not re.fullmatch("[a-zA-Z0-9_-]+/[1-9][0-9]*", model):
        raise ValueError("Expected a checkpoint name and step")
    name, step = model.split("/")
    return f"{name}_{step}", anchor.BASE / name / f"step-{step}.ckpt"


def load_adapter(
    path: Path, device: torch.device, teacher: dict, digest: str,
) -> tuple[AnchorAdapter, ICLearning]:
    """Verify the teacher identity and frozen encoder before reusing its rows."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["selective"]["teacher_sha256"] != digest or state["config"] != teacher["config"]
            or state["selective"]["mode"] not in ("anchor_keys", "anchor_raw")
            or path.stem != "step-" + str(state["selective"]["step"])):
        raise ValueError("Unexpected snapshot type, step or teacher")
    for key, value in state["state_dict"].items():
        if not key.startswith("icl_predictor.tf_icl.blocks.") and not torch.equal(value, teacher["state_dict"][key]):
            raise ValueError("A supposedly frozen tensor changed")
    adapter = AnchorAdapter(**state["reader"]["config"])
    adapter.load_state_dict(state["reader"]["state_dict"])
    backbone = TabICL(**state["config"])
    backbone.load_state_dict(state["state_dict"])
    return adapter.to(device).eval(), backbone.icl_predictor.to(device).eval()


def _factory(args: argparse.Namespace, device: torch.device) -> tuple:
    teacher = torch.load(anchor.OFFICIAL, map_location="cpu", weights_only=True)
    digest = hashlib.sha256(anchor.OFFICIAL.read_bytes()).hexdigest()
    models = {name: load_adapter(path, device, teacher, digest) for name, path in map(_parse, args.models)}
    return models, anchor._reader(device) if "delta" in args.baselines else None


# ---- Message controls
def _read(view: anchor.View, predictor: ICLearning, h: Tensor) -> Tensor:
    with torch.autocast(view.x.device.type, enabled=view.precision != "fp32"):
        score = read_context(predictor, h, view.queries, view.clf.n_classes_)
    return score / view.clf.softmax_temperature


def _methods(
    view: anchor.View,
    ids: Tensor,
    ledger: anchor.DeepLedger,
    learned: tuple,
    args: argparse.Namespace,
    seed: int,
) -> Iterator[tuple]:
    models, reader = learned
    evidence = view.evidence(ids)
    score, costs = ledger.measure(lambda: view.deep(view.support[:, ids]))
    yield "global", score, costs, {}
    if "global_pool" in args.baselines:
        yield "global_pool", evidence.correction(score[0], "pool", .15)[None], costs, {}
    if reader is not None:
        delta, trace = ledger.measure(lambda: view.delta(reader, ids))
        yield "delta", delta, trace, {}
    for name, (adapter, predictor) in models.items():
        measure = anchor.DeepLedger(predictor)
        for shuffle in (False, True):
            modes = [m for m in args.modes if (m == "shuffle") == shuffle]
            if not modes:
                continue
            with torch.autocast(view.x.device.type, enabled=view.precision != "fp32"):
                info = adapter.prepare(
                    predictor, view.keys, view.y[None], ids[None], seed,
                    view.x[None, :len(view.y)], shuffle=shuffle,
                )
            # Preserve the exact label projection of the reference.
            torch.testing.assert_close(info.active, view.support[:, ids], rtol=2e-4, atol=2e-4)
            info.active = view.support[:, ids]
            for mode in modes:
                with torch.autocast(view.x.device.type, enabled=view.precision != "fp32"):
                    h = adapter(info, "all" if shuffle else mode)
                result, stats = measure.measure(lambda: _read(view, predictor, h))
                extra = dict(
                    residual=float((h - info.active).float().norm() / info.active.float().norm().clamp_min(1e-6)),
                    n_edges=(len(view.y) - len(ids)) * min(len(ids), adapter.config["fanout"]),
                )
                yield f"{name}_{mode}", result, stats, extra
                if mode == "all":
                    yield f"{name}_pool", evidence.correction(result[0], "pool", .15)[None], stats, extra


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return anchor._outputs(args, batch, trials, _methods, _factory)


def main() -> None:
    """Report adapted and unadapted controls for each independently trained checkpoint."""
    p = anchor.parser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--baselines", nargs="+", choices=BASES, default=list(BASES))
    args = p.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    if "all" not in args.modes or "global" not in args.baselines:
        p.error("The original anchor and uncorrected baseline must both be present")
    files = [Path(__file__)]
    if "delta" in args.baselines:
        files.append(anchor.READER)
    methods = ["global", *[m for m in args.baselines if m != "global"]]
    for model in args.models:
        name, path = _parse(model)
        files.append(path)
        methods.extend(f"{name}_{m}" for m in [*args.modes, "pool"])
    anchor.evaluate(args, tuple(methods), _outputs, tuple(files))


if __name__ == "__main__":
    main()
