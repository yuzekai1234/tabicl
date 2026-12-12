"""Audit local ordering signals on training partitions, before using them as a gate.

Run these support-only diagnostics from the A800 deployment:
    CUDA_VISIBLE_DEVICES=0 python scripts/diagnose_selective_guidance.py --name a69_axis
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import torch

import eval_clf as bench
from _selective_splits import LONGDEV
from eval_selective import OFFICIAL, RESULTS
from tabicl import TabICLClassifier
from tabicl._model._axis_evidence import axis_evidence


# ---- Support-only diagnostics
ROOT = Path(__file__).resolve().parents[1]


@torch.no_grad()
def _table(name: str, args: argparse.Namespace) -> list[dict]:
    """No loading of validation or test partitions."""
    original, labels = bench._load_talent(name, "train")
    stats = []
    for cap in args.caps:
        ids = bench._subsample(np.arange(len(labels)), labels, cap or None, bench._seed(name, 0))
        clf = TabICLClassifier(
            model_path=OFFICIAL, allow_auto_download=False, n_estimators=1, device="cuda:0",
            random_state=42, use_amp=False, use_fa3=False,
        ).fit(original.iloc[ids], labels[ids])
        (xs, ys), = clf.ensemble_generator_.transform(X=None, mode="train").values()
        x = torch.as_tensor(xs[0], device=clf.device_, dtype=torch.float32)
        y = torch.as_tensor(ys[0], device=clf.device_)
        for trial in args.sample_seeds:
            seed = bench._seed(name, 0, trial)
            record = axis_evidence(x, y, clf.n_classes_, seed)
            stats.append(dict(dataset=name, cap=cap, trial=trial, n=len(x), d=x.size(1), **asdict(record)))
        del clf
    print(name, len(stats), flush=True)
    return stats


def main() -> None:
    """Write one record per table and support probe draw."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--caps", type=int, nargs="+", default=[32768, 0])
    p.add_argument("--sample_seeds", type=int, nargs="+", default=[17, 71, 209, 312, 873])
    args = p.parse_args()
    if (not re.fullmatch("[a-zA-Z0-9_-]+", args.name) or min(args.caps) < 0
            or any(len(set(a)) != len(a) for a in (args.caps, args.sample_seeds))):
        p.error("Invalid run name or support selection")
    dst = RESULTS / args.name
    dst.mkdir(exist_ok=False)
    files = [Path(__file__), OFFICIAL, Path(bench.__file__), ROOT / "scripts/_selective_splits.py"]
    files += sorted((ROOT / "src/tabicl/_model").glob("*.py"))
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (dst / "config.json").write_text(json.dumps(dict(args=vars(args), hashes=hashes), indent=2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stats = pd.DataFrame([s for name in LONGDEV for s in _table(name, args)])
    if (stats.duplicated(["dataset", "trial", "cap"]).any()
            or not np.isfinite(stats.drop(columns="dataset").to_numpy()).all()):
        raise ValueError("Some evidence scores are invalid")
    stats.to_csv(dst / "evidence.csv", mode="x", index=False)
    print("DONE", len(stats))


if __name__ == "__main__":
    main()
