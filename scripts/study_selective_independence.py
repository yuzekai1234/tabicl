"""Check support self-exclusion, batch perturbations and repeat-query costs.

    RUNNER=study_selective_independence GPUS=1,2,3 bash scripts/study_selective.sh a197_independence --repeats 3
    python scripts/study_selective_independence.py --name a197_independence --summary st197_independence

For a float32 control pass --precision fp32 to the worker command. For the
fold-calibrated estimator add --reader fold. Hold neural features fixed
when measuring indirect self-effects through the fitted score projection.
All weights and preprocessing states are fitted before timing a request.
Hold the support and the measured query rows fixed. Separately change
the rest of the query batch, its length and the order of its rows. No
query outcomes are used in the test. AMP need not be bitwise invariant.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import time

import numpy as np
import pandas as pd
import torch

import benchmark_selective_scale as scale
import eval_clf as bench
from _selective_splits import LONGDEV
from tabicl._model._anchor_fold import FoldPrior
from tabicl._model._anchor_memory import _complement
from tabicl._model._anchor_posterior import OmittedPrior, RowMessage
from tabicl._model._tiled_context import tiled_rows
from tabicl.selective import AnchorClassifier


# ---- Hold K and its matching full lookup fixed
LOGS = Path("/data/yzk/tabicl/logs/selective")
GRID = {
    "kv": "t1_codeskv_first/1/0",
    "index": "a1_sample_codesloobothidx_4096_first/1/f25",
    "joint": "a1_sample_codeslooboth_4096_first/1/f25",
}
REQUESTS = (1, 32, 512, 2048, 4096, 0)


@torch.no_grad()
def _self(model: AnchorClassifier) -> list[dict]:
    """Change one active label, but no ID, probe, input or unselected label."""
    prior, ids, seed = model.posterior_, model.ids_, model.sample_seed
    x, y, k = model.support_, model.labels_, len(ids)
    active = x[ids]
    rows = _complement(ids[None], len(y))[0]
    folded = isinstance(prior, FoldPrior)
    if (not torch.equal(prior.index.book.x, torch.cat((x[rows], active))) or len(model.probes_)
            or (not folded and not torch.equal(y[ids], prior.exclusion[0]))):
        raise ValueError("Incomplete or inconsistent archive")
    c = model.engine_.n_classes_
    base = prior.read(active, k)
    engine = model.engine_
    h = tiled_rows(
        engine.model_, active[None], y[ids][None], engine.inference_config_, model.precision_,
        extra_groups=model._extra(active),
    )
    # Only the new pathway is varied. Even the original encoder normally
    # consumes active labels, so keep its output fixed in these comparisons.
    ref = RowMessage(base, k, model.row_gain)(h)[0]
    rng = torch.Generator(device=x.device).manual_seed(seed + 143)
    halves = torch.randperm(k, device=x.device, generator=rng).tensor_split(2)
    counts = torch.bincount(y[ids].long(), minlength=c)
    rare = int(counts[y[ids].long()].argmin())
    tied = prior.index.tied
    frequent = int(tied.mass[tied.inverse[-k:]].argmax())
    random_index = random.Random(seed).sample(range(k), 3)
    records = []
    for j in sorted(set(random_index + [rare, frequent])):
        labels = y[ids].clone()
        labels[j] = (labels[j] + 1) % c
        if folded:
            other = FoldPrior.fit(
                x[rows], y[rows], c, seed, model.row_memory, steps=model.metric_steps, anchors=(active, labels),
            )
            weight_gap = (prior.reader.weight - other.reader.weight).abs().max()
        else:
            other = OmittedPrior.fit(
                x[rows], y[rows], c, seed, model.row_memory, steps=model.metric_steps,
                anchors=(active, labels), leave_one_out=True,
            )
            weight_gap = (prior.reader.weights - other.reader.weights).abs().max()
        updated = other.read(active, k)
        change = (base - updated).abs().amax(dim=1)
        delta = RowMessage(updated, k, model.row_gain)(h)[0]
        own_write = (ref[j] - delta[j]).norm()
        relative = own_write / ref.square().sum(1).mean().sqrt().clamp_min(1.e-8)
        half = next(t for t in halves if (t == j).any())
        locked = h[:, half]
        before = RowMessage(base[half], len(half), model.row_gain)(locked)[0]
        after = RowMessage(updated[half], len(half), model.row_gain)(locked)[0]
        records.append(dict(
            own_write=float(own_write), relative=float(relative), half_score=float(change[half].max()),
            half_write=float((before - after).norm(dim=1).max()), position=j, copies=int(tied.mass[tied.inverse[j - k]]), own=float(change[j]),
            overall=float(change.max()), others=int((change > 1e-5).sum() - (change[j] > 1e-5).long()),
            coefficients=float(weight_gap),
        ))
    return records


# ---- Fixed probes in different prediction batches
def _error(pred: np.ndarray, ref: np.ndarray) -> dict:
    if not (ref.shape == pred.shape and np.isfinite(pred).all() and np.allclose(pred.sum(1), 1., atol=2e-5)):
        raise ValueError("Mismatched probability vectors")
    gap = np.abs(ref - pred).max(1)
    return dict(
        max_diff=float(gap.max()), mean_diff=float(gap.mean()), count=len(pred),
        changed=int((pred.argmax(1) != ref.argmax(1)).sum()), above_1e3=int((gap > 1e-3).sum()),
    )


def _task(args: argparse.Namespace, name: str) -> tuple[list, list, list]:
    split, x, y, queries, _, _, _ = next(scale._tables(args, {"dataset": name}))
    seed = bench._seed(name, split, 17)
    rng = np.random.default_rng(seed)
    queries = queries.iloc[rng.permutation(len(queries))]
    reorder = rng.permutation(len(queries))
    # Keep 128 sentinel values, even when every other test row is different.
    other = np.arange(len(queries)) % 128
    models = {
        mode: scale._new(*scale._resolve(args, point, len(x), args.precision), seed).fit(x, y)
        for mode, point in _grid(args).items()
    }
    if not torch.equal(models["index"].ids_, models["joint"].ids_):
        raise ValueError("Different active IDs between cache policies")
    self_rows = [dict(dataset=name, **row) for row in _self(models["joint"])]
    requests, perturbations, expected = [], [], {}
    for key, model in models.items():
        p = model.predict_proba(queries)
        expected[key] = p
        ref = p[:128]
        replacement = queries.iloc[other]
        changed = model.predict_proba(replacement)[:128]
        perm = model.predict_proba(queries.iloc[reorder])[np.argsort(reorder)]
        perturbations.append(dict(dataset=name, mode=key, test="permutation", **_error(perm, p)))
        perturbations.append(dict(dataset=name, mode=key, test="replacement", **_error(changed, ref)))
        if model.posterior_ is not None:
            # Separate the effect of address selection from the Transformer.
            base = model._query(queries)
            repeat = model._query(replacement)
            for tag, z in (("short", model._query(queries.iloc[:128])), ("other", repeat)):
                score = model.posterior_.read(z)[:128].softmax(1).cpu().numpy()
                orig = model.posterior_.read(base)[:128].softmax(1).cpu().numpy()
                perturbations.append(dict(dataset=name, mode=key, test="reader_" + tag, **_error(score, orig)))
    perturbations.append(dict(
        dataset=name, mode="index", test="joint", **_error(expected["index"], expected["joint"]),
    ))
    # Equal cache policy for repeat times. Only the full comparator keeps N keys.
    order = random.Random(seed)
    for rep in range(-1, args.repeats):
        grid = [(m, q) for m in ("index", "kv") for q in REQUESTS]
        for key, size in order.sample(grid, len(grid)):
            batch = queries.iloc[:size] if size else queries
            torch.cuda.synchronize()
            start = time.perf_counter()
            pred = models[key].predict_proba(batch)
            torch.cuda.synchronize()
            elapsed = 1000 * (time.perf_counter() - start)
            if rep >= 0:
                requests.append(dict(
                    dataset=name, mode=key, size=size, q=len(batch), rep=rep, ms=elapsed,
                    **_error(pred, expected[key][:len(batch)]),
                ))
    return requests, perturbations, self_rows


def _grid(args: argparse.Namespace) -> dict[str, str]:
    grid = GRID
    if args.reader == "fold":
        grid = {key: value.replace("codeslooboth", "codesfold") for key, value in GRID.items()}
    if args.precision == "fp32":
        grid = {key: value.replace("_first/", "_fp32/") for key, value in grid.items()}
    return grid


def _study(args: argparse.Namespace) -> None:
    args.suite, args.catalog, args.ckpt = "longdev", "a53_catalog", scale.OFFICIAL
    args.min_train, args.max_native, args.datasets = 16384, 0, None
    args.train_cap, args.query_cap, args.target, args.seed = 0, 0, 8192, 42
    jobs = scale._work(args)
    dst = scale.RESULTS / args.name
    dst.mkdir(exist_ok=True)
    meta = scale._fingerprint(args, jobs)
    meta["runner"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    meta["grid"], meta["sizes"] = _grid(args), REQUESTS
    with (dst / f"grid_{args.shard:02d}.json").open("x") as fp:
        json.dump(meta, fp, indent=2, default=str)
    with scale._resident(True, scale.OFFICIAL):
        for task in jobs:
            name = task["dataset"]
            for kind, rows in zip(("requests", "perturb", "self"), _task(args, name)):
                pd.DataFrame(rows).to_csv(dst / f"{kind}_{name}.csv", index=False, mode="x")
            print(name, "done", flush=True)


def _report(args: argparse.Namespace) -> None:
    root = scale.RESULTS / args.name
    if (LOGS / args.name / "exit_code").read_text().strip() != "0":
        raise ValueError("Incomplete study")
    meta = [json.loads(p.read_text()) for p in sorted(root.glob("grid_*.json"))]
    spec = meta[0]["args"]
    if (len(meta) != spec["shards"] or sorted(n for m in meta for n in m["jobs"]) != sorted(LONGDEV)
            or any(m != dict(meta[0], jobs=m["jobs"], args=dict(spec, shard=j)) for j, m in enumerate(meta))):
        raise ValueError("Inconsistent provenance")

    def read(tag: str) -> pd.DataFrame:
        return pd.concat([pd.read_csv(root / f"{tag}_{name}.csv") for name in LONGDEV], ignore_index=True)

    requests, perturb, own = map(read, ("requests", "perturb", "self"))
    keys = ["dataset", "size", "mode", "rep"]
    expected = pd.MultiIndex.from_product(
        [LONGDEV, meta[0].get("sizes", (1, 32, 512, 0)), ("index", "kv"), range(spec["repeats"])], names=keys,
    )
    if (not requests.set_index(keys).sort_index().index.equals(expected.sort_values())
            or not np.isfinite(requests.ms).all() or len(perturb) != 11 * len(LONGDEV)
            or not own.groupby("dataset").size().between(3, 5).all()):
        raise ValueError("Incomplete audit grid")
    med = requests.groupby(keys[:-1], as_index=False).median(numeric_only=True)
    base = med[med["mode"] == "kv"].set_index(keys[:2]).ms
    med = med.join(base.rename("full_ms"), on=keys[:2])
    med["log_speed"] = np.log(med.full_ms / med.ms)
    summary = med.groupby(["size", "mode"], as_index=False).mean(numeric_only=True)
    summary["speed"] = np.exp(summary.log_speed)
    dst = scale.RESULTS / args.summary
    dst.mkdir(exist_ok=False)
    for tag, frame in (("summary", summary), ("tables", med), ("pairs", requests), ("perturb", perturb), ("self", own)):
        frame.to_csv(dst / f"{tag}.csv", mode="x", index=False)
    print("self maximum", own.own.max(), "perturbation maximum", perturb.max_diff.max(), "requests", len(requests))


def main() -> None:
    """Audit query independence and cold/hot label usage on the same real supports."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--summary")
    p.add_argument("--reader", choices=("loo", "fold"), default="loo")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--precision", choices=("amp", "fp32"), default="amp")
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    args = p.parse_args()
    if (not 0 <= args.shard < args.shards <= len(LONGDEV) or args.repeats < 1
            or any(not re.fullmatch(r"[a-zA-Z0-9_-]+", s) for s in (args.name, args.summary or args.name))):
        p.error("Invalid worker or output")
    if args.summary:
        _report(args)
    else:
        _study(args)


if __name__ == "__main__":
    main()
