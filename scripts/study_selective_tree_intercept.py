"""Audit a collapse in the external tree control, separately from the primary model.

    RUNNER=study_selective_tree_intercept GPUS=0 bash scripts/study_selective.sh a284_check
    python scripts/study_selective_tree_intercept.py --name a284_check --summary intercept_284

One deliberately selected diagnostic case. Repeat the original controls
without changing their artifacts. Then set a fixed multiclass intercept
only in the external tree trained on U. This cannot replace the locked run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import xgboost as xgb

import benchmark_selective_scale as scale
import eval_clf as bench
import study_selective_anchor as anchor
import study_selective_boost_write as original
import study_selective_loo as study
import study_selective_native as native
from study_selective_bound import _bounded


# ---- Single outlier from a229_boost
DATASET = "accelerometer"
TRIALS = (17, 71, 209)
ARMS = ("late", "lateU", "writeU", "switchU", "dual")
VARIANTS = ("auto", "scalar")


@torch.inference_mode()
def _run(args: argparse.Namespace) -> None:
    root = native.RUNS / args.name
    root.mkdir(exist_ok=False)
    files = [Path(k) for k in [__file__, original.__file__, original.external.__file__, anchor.OFFICIAL]]
    meta = dict(dataset=DATASET, version=xgb.__version__, trials=TRIALS, modes=VARIANTS,
                hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (root / "config.json").write_text(json.dumps(meta, indent=2))
    batch, = scale._tables(args, dict(dataset=DATASET))
    split, xt, yt, xq, yq, tr, te = batch
    clf, x, y, order = study._view((DATASET, split, xt, yt, xq), 42, True)
    key = scale._key(args.suite, DATASET, split, tr, te)
    n, c = len(y), clf.n_classes_
    k = (n + 3) // 4
    ledger = anchor.DeepLedger(clf.model_.icl_predictor)
    classes = np.unique(np.concatenate([yt, yq]))
    teacher = x.new_zeros((len(yq), c))
    rows = []
    for trial in TRIALS:
        seed = bench._seed(DATASET, split, trial)
        ids, probes = study._choose(x[:n], y, c, k, seed, 4096, "sample")
        omitted = torch.ones(n, device=x.device, dtype=torch.bool)
        omitted[ids] = False
        train, labels = x[:n][omitted], y[omitted]
        total = torch.bincount(y.long(), minlength=c).tolist()
        counts = torch.bincount(labels.long(), minlength=c).tolist()
        test = torch.cat((x[ids], x[n:]))
        fit = xgb.train
        for variant in VARIANTS:
            info = {}

            def train_boost(params: dict, *a, **kw):
                if variant == "scalar":
                    params = dict(params, base_score=.5)
                model = fit(params, *a, **kw)
                header = json.loads(model.save_config())["learner"]
                info["intercept"] = header["learner_model_param"]["base_score"]
                return model

            with patch.object(xgb, "train", train_boost):
                scores = original.external._boost(train, labels, test, c, seed)[256]

            def prepared(*_args):
                return teacher, scores, {"diagnostic": True, "variant": variant, "trial": trial}

            diag = dict(trial=trial, variant=variant, active_sha=anchor._signature(ids), row_key=key,
                        n_counts=json.dumps(total), u_counts=json.dumps(counts), **info,
                        max_abs=float(scores.abs().max()), distinct=int(scores[k:].argmax(1).unique().numel()))
            # All accepted results below are independent of teacher, full
            # logits, and the ledger for a full forward. Skip those outputs.
            with patch.object(original, "_forests", prepared):
                for tag, logits, cost in original._methods(
                    args, clf, x, y, seed, ids, probes, ledger, teacher, {"calls": [1] * 12},
                ):
                    if tag not in ARMS:
                        continue
                    for slot, expected in dict(support=k, query=len(yq), calls=1, summary=0,
                                               pairs=k * k, query_pairs=k * len(yq)).items():
                        if cost.get(slot) != [expected] * 12:
                            raise ValueError("Invalid deep budget")
                    prob = logits.softmax(1).cpu().numpy()[:, order]
                    row = bench.metrics(yq, clf.classes_, prob, classes)
                    rows.append(dict(**diag, arm=tag, **row))
            print(diag, flush=True)
    pd.DataFrame(rows).to_csv(root / "comparisons.csv", index=False, mode="x")


def _summarize(args: argparse.Namespace) -> None:
    if (native.LOGS / args.name / "exit_code").read_text().strip() != "0":
        raise ValueError("Missing diagnostic process")
    raw, _ = native._read("a229_boost")
    x = pd.read_csv(native.RUNS / args.name / "comparisons.csv")
    controls = raw[raw.dataset.eq(DATASET) & raw.suite.eq("talent")].copy()
    controls["arm"] = controls.strategy.str.removeprefix("sample_")
    keys = ["trial", "row_key", "active_sha", "arm"]
    tests = x[x.variant.eq("auto") | x.arm.isin(["late", "dual"])]
    dual = tests.merge(controls[keys + ["auc", "logloss"]], on=keys, validate="many_to_one", suffixes=("", "_ref"))
    if (set(zip(x.variant, x.arm, x.trial)) != {(v, a, i) for v in VARIANTS for a in ARMS for i in TRIALS}
            or len(dual) != len(tests) or len(x) != len(TRIALS) * len(ARMS) * len(VARIANTS)
            or not np.isfinite(x[["auc", "logloss", "max_abs"]]).all().all()):
        raise ValueError("Inconsistent trial or identity")
    for field in ("auc", "logloss"):
        np.testing.assert_allclose(dual[field], dual[field + "_ref"], rtol=0., atol=1.e-5)
    dst = native.RUNS / args.summary
    dst.mkdir(exist_ok=False)
    x.groupby(["variant", "arm"], as_index=False)[["auc", "logloss", "max_abs", "distinct"]].mean().to_csv(
        dst / "summary.csv", index=False, mode="x",
    )
    x.to_csv(dst / "tables.csv", index=False, mode="x")
    print("Verified", len(dual), "unchanged predictions by table-level metrics")


def main() -> None:
    """Repeat the original path with one controlled external intervention."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--summary")
    p.set_defaults(suite="talent", train_cap=0, query_cap=0, encoder="first")
    args = p.parse_args()
    if (args.shards != 1 or args.shard or not all(
        re.fullmatch("[a-zA-Z0-9_-]+", k) for k in (args.name, args.summary or args.name)
    )):
        p.error("Use one device and fresh run labels")
    if args.summary:
        _summarize(args)
    else:
        with _bounded():
            _run(args)


if __name__ == "__main__":
    main()
