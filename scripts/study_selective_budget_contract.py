"""Audit the public K-row recipe against research readers on long development tables.

    RUNNER=study_selective_budget_contract GPUS=7 bash scripts/study_selective.sh a308_contract
    python scripts/study_selective_budget_contract.py --name a308_contract --summary contract_308

One serial process, one official checkpoint. Do not report these instrumented
passes as latency evidence. Readouts use the same N training rows and preserve
the query order after three uneven chunk calls, in reverse chunk order.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import gc
import hashlib
import json
from pathlib import Path
import re
from typing import Callable
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import _selective_delivery as study
import _selective_interaction_reader as readers
from tabicl.selective import AnchorClassifier


# ---- Distinguish joint calls, cache prefill and cache lookups
POINTS = {"resolution": "bareresolution", "pair_variance": "barepairvariance",
          "pair_output_only": "barepairlate"}
READS = ("research", "api", "cache", "chunks")


def _lookup(model: AnchorClassifier, query, parts: int) -> tuple[np.ndarray, int]:
    blocks = model.engine_.model_.icl_predictor.tf_icl.blocks
    slots = np.zeros((len(blocks), 3), dtype=np.int64)

    def observe(i: int) -> Callable:
        def hook(module, args, kwargs):
            q = args[0] if args else kwargs["q"]
            cache = kwargs.get("cached_kv")
            if (kwargs.get("train_size") is not None or cache is not model.kv_.deep[i]
                    or cache.key.size(-2) != len(model.ids_) or cache.value.size(-2) != len(model.ids_)):
                raise ValueError("Unexpected cache refresh or size")
            slots[i] += [1, q.numel() // q.size(-1), cache.key.size(-2)]
        return hook

    buckets = _buckets(len(query), parts)
    with ExitStack() as stack:
        for i, block in enumerate(blocks):
            stack.callback(block.register_forward_pre_hook(observe(i), with_kwargs=True).remove)
        output = []
        for ids in reversed(buckets):
            part = query.iloc[ids] if hasattr(query, "iloc") else query[ids]
            output.append(model.predict_proba(part))
        result = np.concatenate(output[::-1])
    if len(blocks) != 12 or (slots != [parts, len(query), parts * len(model.ids_)]).any():
        raise ValueError("Incorrect query accounting")
    return result, int(slots[:, 1].sum())


def _buckets(n: int, parts: int) -> list[slice]:
    if parts not in (1, 3) or n < parts:
        raise ValueError("Expected one full batch or three nonempty pieces")
    if parts == 1:
        return [slice(0, n)]
    half = (n + 1) // 2
    return [slice(0, 1), slice(1, half), slice(half, n)]


class _Cached(AnchorClassifier):
    """Count actual prefill calls through the public cache path."""

    def _prefill(self) -> None:
        ledger = study.DeepLedger(self.engine_.model_.icl_predictor)
        _, self.prefill_ = ledger.measure(super()._prefill)
        study._verify_trace(self.prefill_, len(self.ids_), 0)


# ---- Compare the same IDs, official classes and scores without retaining private data
@torch.no_grad()
def _measure(args: argparse.Namespace, task: dict, variant: str, batch: tuple) -> list[dict]:
    split, x, y, query, target, _, _ = batch
    name, k = task["dataset"], (len(y) + 3) // 4
    seed = study.bench._seed(name, split, 17)
    baseline, assigned, classes = None, None, None
    rows = []
    for mode in READS:
        if mode == "research":
            with patch.dict(study.TERMS, dict.fromkeys(readers.POINTS)):
                model = readers._estimator(args, POINTS[variant] + "25", len(y), seed).fit(x, y)
            classes, assigned = model.classes_, study._selection_sha(model)
        elif mode != "chunks":
            cls = _Cached if mode == "cache" else AnchorClassifier
            model = cls.from_budget(args.ckpt, k, sample_seed=seed, variant=variant, device="cuda:0",
                                    cache="index" if mode == "cache" else False).fit(x, y)
        if (model.support_slots_ != k or model.n_contexts_ != 1 or model.ids_.unique().numel() != k
                or len(model.probes_) or study._selection_sha(model) != assigned
                or not np.array_equal(model.classes_, classes)):
            raise ValueError("Budget or calibration split changed")
        if mode in ("research", "api"):
            trace = study.DeepLedger(model.engine_.model_.icl_predictor)
            proba, stats = trace.measure(lambda: model.predict_proba(query))
            study._verify_trace(stats, k, len(query))
            updates, queries = sum(stats["support"]), sum(stats["query"])
        else:
            proba, queries = _lookup(model, query, 3 if mode == "chunks" else 1)
            updates = sum(model.prefill_["support"]) if mode == "cache" else 0
        if baseline is None:
            baseline = proba
        diff = _difference(baseline, proba)
        scores = study.bench.metrics(target, classes, proba, np.unique(np.concatenate([y, target])))
        rows.append(dict(dataset=name, n=len(y), q=len(query), k=k, variant=variant, mode=mode,
                         assigned=assigned, updates=updates, queries=queries, cache=model.cache_bytes_ / 2**20,
                         auc=scores["auc"], logloss=scores["logloss"], **diff))
        if mode != "cache":
            del model
            gc.collect()
    return rows


def _difference(reference: np.ndarray, p: np.ndarray) -> dict:
    if (p.shape != reference.shape or p.ndim != 2 or not np.isfinite(p).all()
            or np.any(p < 0) or not np.allclose(p.sum(axis=1), 1., atol=2.e-5)):
        raise ValueError("Invalid probabilities")
    gap = abs(reference.astype(float) - p)
    digest = hashlib.sha256(np.ascontiguousarray(p).tobytes()).hexdigest()
    return dict(sha=digest, mean=gap.mean(), maximum=gap.max(), p99=np.quantile(gap, .99),
                flipped=(p.argmax(1) != reference.argmax(1)).mean())


def _verify(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = ["variant", "dataset"]
    if (len(raw) != 8 * len(POINTS) * len(READS) or raw.dataset.nunique() != 8
            or set(raw.variant) != set(POINTS) or set(raw["mode"]) != set(READS)
            or raw.duplicated(keys + ["mode"]).any() or raw.isna().any().any()
            or not np.isfinite(raw.select_dtypes("number")).all().all()
            or raw.groupby("dataset")[["n", "q", "k", "assigned"]].nunique().ne(1).any().any()
            or not (raw.k == (raw.n + 3) // 4).all() or not (raw.queries == 12 * raw.q).all()
            or not (raw.updates == np.where(raw["mode"] == "chunks", 0, 12 * raw.k)).all()
            or not raw.sha.str.fullmatch("[0-9a-f]{64}").all()):
        raise ValueError("Incomplete API comparison")
    ref = raw[raw["mode"] == "research"][keys + ["auc", "logloss", "sha"]]
    paired = raw.merge(ref, on=keys, how="left", suffixes=("", "_ref"), validate="many_to_one")
    paired["d_auc"] = 100 * (paired.auc - paired.auc_ref)
    paired["d_logloss"] = paired.logloss - paired.logloss_ref
    paired["identical"] = paired.sha == paired.sha_ref
    result = paired.groupby(["variant", "mode"]).agg(
        tasks=("dataset", "size"), identical=("identical", "sum"), mean=("mean", "mean"),
        maximum=("maximum", "max"), p99=("p99", "max"), flipped=("flipped", "mean"),
        d_auc=("d_auc", "mean"), d_logloss=("d_logloss", "mean"),
        max_abs_auc=("d_auc", lambda a: a.abs().max()), max_abs_ll=("d_logloss", lambda a: a.abs().max()),
        max_cache=("cache", "max"),
    ).reset_index()
    return paired, result


# ---- Keep the executable and checkpoint identity alongside the aggregates
def main() -> None:
    """Measure the frozen API on development or verify a completed experiment."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--summary")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.set_defaults(collection="development", seed=42, catalog="a53_catalog", ckpt=study.scale.OFFICIAL,
                   tabarena_repeats=1, train_cap=0, query_cap=0, target=8192, original_delta=False)
    args = p.parse_args()
    if (args.shard or args.shards != 1 or not all(re.fullmatch("[A-Za-z0-9_-]+", v)
                                                  for v in (args.name, args.summary or args.name))):
        p.error("One process and plain study identifiers required")
    root = study.scale.RESULTS / args.name
    if not args.summary:
        import inspect
        from tabicl._model import _anchor_exact, _anchor_fold, _anchor_posterior, attention
        from tabicl import _sdpa_batch

        tasks = study._tasks(args)
        root.mkdir(exist_ok=False)
        meta = study.native._manifest(args, tasks)
        for file in [__file__, readers.__file__, study.__file__, inspect.getfile(AnchorClassifier),
                     _anchor_exact.__file__, _anchor_fold.__file__, _anchor_posterior.__file__,
                     attention.__file__, _sdpa_batch.__file__]:
            meta["hashes"][str(file)] = hashlib.sha256(Path(file).read_bytes()).hexdigest()
        with (root / "config.json").open("x") as f:
            json.dump(dict(points=POINTS, **meta), f, default=str)
        for i, task in enumerate(tasks):
            batch = next(iter(study._tables(args, task)))
            rows = []
            for variant in POINTS:
                block = _measure(args, task, variant, batch)
                print(task["dataset"], variant, [x["maximum"] for x in block], flush=True)
                rows.extend(block)
            pd.DataFrame(rows).to_csv(root / f"table_{i}.csv", mode="x", index=False)
        return
    if (study.native.LOGS / args.name / "exit_code").read_text().strip() != "0":
        raise ValueError("Incomplete comparison")
    raw = pd.concat([pd.read_csv(path) for path in sorted(root.glob("table_*.csv"))], ignore_index=True)
    paired, result = _verify(raw)
    dest = study.scale.RESULTS / args.summary
    dest.mkdir(exist_ok=False)
    paired.to_csv(dest / "tables.csv", mode="x", index=False)
    result.to_csv(dest / "summary.csv", mode="x", index=False)
    print("Audited", len(raw), "predictions, API max absolute discrepancy",
          result.loc[result["mode"] == "api", "maximum"].max())


if __name__ == "__main__":
    main()
