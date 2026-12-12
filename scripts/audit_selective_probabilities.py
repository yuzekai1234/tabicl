"""Development-only audit of per-class posterior pooling after selective inference.

Usage on A800 after scripts/study_selective.py --save_scores --max_test 0:
    python scripts/audit_selective_probabilities.py --run a74_all --out s75_all \
        --strategy gate_continuous_value --profiles 2/75 2/90 4/90

Reads only the development validation targets, separately from computing
candidate probabilities. Require exact agreement with the original baseline
before scoring any alternatives. Filter to complete grids in all summaries.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch
from torch import Tensor

import eval_clf as bench
from _selective_splits import LONGDEV
from benchmark_selective_scale import _reliability
from eval_selective import RESULTS
from study_selective import LOGS, _validate
from tabicl._model._partition import route_mass


# ---- Aggregation of the same expert logits
def _alternatives(
    logits: Tensor,
    mass: Tensor,
    counts: Tensor,
    prior: Tensor,
    temperature: float,
) -> dict[str, Tensor]:
    """For each independent query, compare a fixed set of score and probability rules."""
    q, g, c = logits.shape
    if (mass.shape != (q, g) or counts.shape != (g, c) or prior.shape != (c,) or temperature <= 0
            or not torch.isfinite(logits).all() or not torch.isfinite(mass).all()
            or (mass < 0).any() or not torch.allclose(mass.sum(1), torch.ones_like(mass[:, 0]))):
        raise ValueError("Invalid probability audit inputs")
    weights = mass.unsqueeze(-1)
    score = logits / temperature
    logp = score.log_softmax(-1)
    aggregate = (weights * score).sum(1)
    arithmetic = (weights * logp.exp()).sum(1)
    geometric = aggregate.softmax(1)
    # Interpolate the Jensen gap class by class only for scarce labels.
    gap = arithmetic.clamp_min(1e-20).log() - (weights * logp).sum(1)
    tail = prior < 0.05
    held = (counts < 8).float()
    missing = (weights * held).sum(1)
    sharpen = (mass.square() / mass.square().sum(1, keepdim=True)).unsqueeze(-1)
    soften = (mass.sqrt() / mass.sqrt().sum(1, keepdim=True)).unsqueeze(-1)
    distributed = 1 - mass.amax(1, keepdim=True)
    return {
        "original": geometric,
        "arithmetic": arithmetic,
        "blend": geometric.lerp(arithmetic, 0.25),
        "confidence": geometric.lerp(arithmetic, distributed),
        "rare_gap": (aggregate + gap * tail).softmax(1),
        "rare_half": (aggregate + .5 * gap * tail).softmax(1),
        "sparse_gap": (aggregate + gap * missing).softmax(1),
        "cool": (aggregate / .95).softmax(1),
        "warm": (aggregate / 1.05).softmax(1),
        "concentrate": (sharpen * score).sum(1).softmax(1),
        "disperse": (soften * score).sum(1).softmax(1),
    }


def _metrics(
    y: np.ndarray, labels: np.ndarray, p: np.ndarray, train: np.ndarray,
) -> tuple[dict, list[dict]]:
    if (not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1., atol=1e-5)
            or not np.isin(y, labels).all() or not np.array_equal(labels, np.unique(train))):
        raise ValueError("Unexpected vocabulary or probabilities")
    metrics = bench.metrics(y, labels, p, labels) | _reliability(train, y, labels, p)
    stats = []
    for i, name in enumerate(labels):
        mask = y == name
        values = p[mask, i]
        stats.append(dict(
            class_id=i, frequency=(train == name).mean(), observations=int(mask.sum()),
            auc_ovr=roc_auc_score(mask, p[:, i]) if mask.any() and not mask.all() else np.nan,
            loss=-np.log(values.clip(1e-15, 1)).mean() if mask.any() else np.nan,
            mean_p=p[:, i].mean(), mean_true=values.mean() if mask.any() else np.nan,
        ))
    return metrics, stats


# ---- Validate the saved inputs and labels
def _load(name: str) -> tuple[pd.DataFrame, dict]:
    root = RESULTS / name
    if (LOGS / name / "exit_code").read_text().strip() != "0":
        raise ValueError("Incomplete run")
    files = sorted(root.glob("study_*.csv"))
    meta = [json.loads(f.with_suffix(".json").read_text()) for f in files]
    spec = meta[0]["args"]
    if (not spec["save_scores"] or spec["max_test"] or spec["datasets"] or len(files) != spec["shards"]
            or any(m["hashes"] != meta[0]["hashes"] or m["args"] != dict(spec, shard=i)
                   for i, m in enumerate(meta))):
        raise ValueError("Expected full development queries, unmodified layouts and identical hashes")
    scores = _validate(pd.concat([pd.read_csv(f) for f in files], ignore_index=True), spec)
    return scores, spec


def _labels(name: str, spec: dict, root: Path) -> tuple:
    with np.load(root / f"{name}_0_dense.npz", allow_pickle=False) as data:
        labels, pred = data["classes"], data["probabilities"]
    _, tr = bench._load_talent(name, "train")
    _, y = bench._load_talent(name, "val")
    ids = bench._subsample(np.arange(len(tr)), tr, spec["max_train"], bench._seed(name, 0))
    # The TALENT loader normalizes the label vocabulary to strings.
    train, y = tr[ids].astype(str), y.astype(str)
    return train, y, labels, pred


def _deltas(
    pair: dict,
    scores: dict,
    baseline: dict,
    original: dict,
) -> dict:
    out = dict(pair, **scores)
    for key, value in scores.items():
        factor = 100. if key in ("auc", "acc", "auc_ovr") else 1.
        if value is None:
            if baseline[key] is not None or original[key] is not None:
                raise ValueError("Tail metric availability changed for identical query labels")
            out["d_" + key] = out["vs_" + key] = np.nan
            continue
        out["d_" + key] = factor * (value - baseline[key])
        out["vs_" + key] = factor * (value - original[key])
    return out


@torch.no_grad()
def _evaluate(
    args: argparse.Namespace, scores: pd.DataFrame, spec: dict, reader=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = RESULTS / args.run
    examples, breakdown = [], []
    profile = scores[(scores.strategy == args.strategy) & scores.profile.isin(args.profiles)]
    if set(profile.profile) != set(args.profiles) or set(profile.dataset) != set(LONGDEV):
        raise ValueError("Missing datasets or configurations")
    for name, samples in profile[profile.policy == args.policy].groupby("dataset"):
        train, y, classes, dense = _labels(name, spec, root)
        base, ref = _metrics(y, classes, dense, train)
        for row in samples.itertuples():
            g, pct = row.profile.split("/")
            path = root / f"{name}_{row.split}_{row.trial}_{g}_{pct}_{args.strategy}.npz"
            with np.load(path, allow_pickle=False) as arr:
                logits, weights, counts, prior = [
                    torch.as_tensor(arr[v], device=args.device, dtype=torch.float32)
                    for v in ("logits", "mass", "counts", "prior")
                ]
                temp = float(arr["temperature"])
                layout = str(arr["layout"])
            mass = route_mass(weights, args.policy)
            methods = _alternatives(logits, mass, counts, prior, temp)
            if reader is not None:
                methods = {"original": methods["original"], **reader(logits, mass, counts, prior, temp)}
            for variant, prob in methods.items():
                values, detail = _metrics(y, classes, prob.cpu().numpy(), train)
                if variant == "original":
                    if (abs(values["auc"] - row.auc) > 2e-5 or abs(values["logloss"] - row.logloss) > 5e-6
                            or not np.isclose(row.auc - row.d_auc / 100, base["auc"])):
                        raise ValueError(f"Saved score or label mismatch: {path}")
                    original, individual = values, detail
                info = dict(dataset=name, profile=row.profile, trial=row.trial, method=variant, layout=layout)
                examples.append(_deltas(info, values, base, original))
                for j, stats in enumerate(detail):
                    breakdown.append(_deltas(info, stats, ref[j], individual[j]))
        print(name, len(samples), flush=True)
    return pd.DataFrame(examples), pd.DataFrame(breakdown)


# ---- Macro summaries
def _report(examples: pd.DataFrame, breakdown: pd.DataFrame, out: str) -> None:
    dst = RESULTS / out
    if examples.empty or examples.duplicated(["dataset", "profile", "trial", "method"]).any():
        raise ValueError("Missing or repeated scores")
    tables = examples.groupby(["profile", "method", "dataset"], as_index=False).mean(numeric_only=True)
    classes = breakdown.groupby(["profile", "method", "dataset", "class_id"], as_index=False).mean(numeric_only=True)
    summary = tables.groupby(["profile", "method"], as_index=False).mean(numeric_only=True)
    dst.mkdir(exist_ok=False)
    for key, data in (("summary", summary), ("tables", tables), ("classes", classes), ("pairs", examples)):
        data.to_csv(dst / f"{key}.csv", index=False, mode="x")
    print("Saved", dst, len(examples), "predictions and", len(classes), "per-class results", flush=True)


def main() -> None:
    """Run the audit with the same labels and query order as the original experiment."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--profiles", nargs="+", default=["2/75", "2/90", "4/90"])
    p.add_argument("--strategy", default="gate_continuous_value")
    p.add_argument("--policy", default="top2", choices=["soft", "top2", "hard", "mass90"])
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    if not all(re.fullmatch("[a-zA-Z0-9_-]+", s) for s in [args.run, args.out]):
        p.error("Invalid directory name")
    data, spec = _load(args.run)
    _report(*_evaluate(args, data, spec), args.out)


if __name__ == "__main__":
    main()
