"""Measure mixer transfer on archived development predictions.

On A800 after a completed training run in a new checkpoint directory:
    python scripts/replay_selective_mixer.py --run a74_all --out s76_all \
        --models a76_pilot/256 --profiles 2/75 2/90 4/75 4/90
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import torch
from torch import Tensor

from audit_selective_probabilities import _evaluate, _load, _report
from eval_selective import OFFICIAL, RESULTS
from study_selective import LOGS
from tabicl._model._regional_mixer import RegionalMixer


# ---- Snapshot and backbone verification
WEIGHTS = Path("/data/yzk/tableicl/checkpoints/rars")


def _read(name: str, teacher: str, device: str) -> tuple[RegionalMixer, str]:
    if not re.fullmatch(r"[A-Za-z0-9_-]+/[1-9][0-9]*", name):
        raise ValueError("Expect a run and step")
    run, step = name.split("/")
    if (LOGS / run / "exit_code").read_text().strip() != "0":
        raise ValueError("Training did not end successfully")
    path = WEIGHTS / run / f"step-{step}.ckpt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    meta = state["selective"]
    if meta["mode"] != "reader_mixer" or meta["teacher_sha256"] != teacher or meta["step"] != int(step):
        raise ValueError("Unexpected training mode, step or backbone")
    model = RegionalMixer(**state["reader"]["config"])
    model.load_state_dict(state["reader"]["state_dict"], strict=True)
    return model.to(device).eval(), hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def _replay(
    readers: dict[str, RegionalMixer],
    logits: Tensor,
    mass: Tensor,
    counts: Tensor,
    prior: Tensor,
    temperature: float,
) -> dict[str, Tensor]:
    """All learned rules see the same fixed, possibly sparse routing weights."""
    results = {}
    for name, mixer in readers.items():
        if mixer.temperature != temperature:
            raise ValueError("Softmax temperature differs from training")
        scores = []
        for part, route in zip(logits.split(4096), mass.split(4096)):
            scores.append(mixer(part[None], route[None], counts[None], prior[None])[0])
        results[name] = (torch.cat(scores) / temperature).softmax(-1)
    return results


def main() -> None:
    """Replay without passing evaluation labels into the mixer."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--models", required=True, nargs="+")
    p.add_argument("--profiles", nargs="+", default=["2/75", "2/90", "4/75", "4/90"])
    p.add_argument("--strategy", default="gate_continuous_value")
    p.add_argument("--policy", default="top2", choices=["soft", "top2", "hard", "mass90"])
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    if (not all(re.fullmatch("[a-zA-Z0-9_-]+", s) for s in [args.run, args.out])
            or len(set(args.models)) != len(args.models)):
        p.error("Invalid directory name or duplicate snapshot")
    teacher = hashlib.sha256(OFFICIAL.read_bytes()).hexdigest()
    inputs, spec = _load(args.run)
    data = {name: _read(name, teacher, args.device) for name in args.models}
    readers = {k: value[0] for k, value in data.items()}
    stats = _evaluate(args, inputs, spec, lambda *values: _replay(readers, *values))
    _report(*stats, args.out)
    hashes = {k: value[1] for k, value in data.items()}
    metadata = dict(args=vars(args), hashes=hashes, teacher=teacher)
    (RESULTS / args.out / "config.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
