"""Reproduce train-only diagnostics. Run on A800 with a fresh name.

    RARS_STUDY=mix RARS_RUNNER=study_rars_dev bash scripts/run_rars_joint.sh mix dev 16

Choose sampling, inner2, entry or mix. These are exploratory, not test-set methods.
The archived inner1 uses a different version of the reader.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterator
import json
import os
import warnings

import numpy as np
import torch
from torch import Tensor

import _rars_joint as joint
from _rars_thin import thin
from _selective_global_columns import carry_rows
from study_rars_joint import ARENA, TALENT, ROOT, bench, paper, scale, work, _bounded, _marginal, _views
from tabicl._model._selective import read_context


# ---- Probe the effect of sampling, then the two paths for full-data evidence
def _sampling(views: list, labels: Tensor, c: int, name: str, split: str) -> Iterator[tuple]:
    table = views[0][0]
    n, k = len(labels), (len(labels) + 3) // 4
    for trial in paper.SEEDS:
        seed = bench._seed(name, split, trial)
        proxy = table if c <= 10 else argparse.Namespace(x=table.x, y=labels, c=c)
        pure, _ = work._select(proxy, k, seed, True)
        old, _ = work._select(proxy, k, seed, False)
        matched, cost = thin(table.x, labels, pure, seed)
        outputs = Counter()
        for arm, ids in zip(("old", "pure", "thin"), (old, pure, matched)):
            for t, mapping in views:
                ctx = work.Context(t, ids)
                raw = ctx.evaluate()
                shift, _ = work._prevalence(t, ids)
                outputs[arm] += raw.logits[:, mapping]
                outputs[arm + "_prior"] += (raw.logits + shift)[:, mapping]
        yield dict(seed=trial, k=k, thin_cost=cost), outputs


def _predict(views: list, labels: Tensor, c: int, name: str, split: str, study: str) -> Iterator[tuple]:
    if study == "sampling":
        yield from _sampling(views, labels, c, name, split)
        return
    table = views[0][0]
    paper.sources.Source = paper.Screen
    n, k = len(labels), (len(labels) + 3) // 4
    query, common = joint.bank(table.x, labels, table.query, c)
    for trial in (17,):
        seed = bench._seed(name, split, trial)
        proxy = table if c <= 10 else argparse.Namespace(x=table.x, y=labels, c=c)
        ids, select = work._select(proxy, k, seed, True)
        ids, swap = thin(table.x, labels, ids, seed)
        scores, order, bill, weights = joint.evidence(table.x, labels, ids, c, query, seed)
        costs = Counter(vars(common)) + Counter(vars(bill))
        costs["matrix"] += swap + select["total"].get("matmul", 0)
        outputs = Counter()
        for t, mapping in views:
            ctx = work.Context(t, ids)
            shift, _ = work._prevalence(t, ids)
            raw = ctx.evaluate()
            costs["neural"] += sum(raw.cost.values())
            z = _marginal(scores, mapping, t.c)
            if study == "mix":
                src, sparse, _ = paper.sources.prepare(t, ids, seed, "sparse")
                old_delta, _ = work._write(ctx, sparse, src.order, "resolution")
                old = ctx.evaluate(old_delta)
                outputs["sparse"] += sparse[k:, mapping]
                outputs["old"] += old.logits[:, mapping]
            delta, charge = work._write(ctx, z, order, "resolution")
            costs["write"] += charge["total"].get("matmul", 0)
            costs["write_solve"] += charge["total"].get("solve", 0)
            updated = ctx.evaluate(delta)
            outputs["raw"] += raw.logits[:, mapping]
            outputs["prior"] += (raw.logits + shift)[:, mapping]
            outputs["write"] += (updated.logits + shift)[:, mapping]
            outputs["digit"] += z[k:, mapping]
            if study == "entry":
                col = t.model.col_embedder
                extra = z[:, :1] - z[:, 1:] if t.c == 2 else z - z.mean(1, keepdim=True)
                extra = ((extra - extra[:k].mean(0)) / extra[:k].std(0).clamp_min(.01)).clamp(-4., 4.)
                extra = extra[None, :, :, None].expand(-1, -1, -1, col.in_linear.in_features)
                for tag, depth, add in [("col", 3, None), ("append", 0, extra), ("both", 3, extra)]:
                    h = carry_rows(t.model, torch.cat((t.x, t.query)), t.y, ids, t.config, depth, add)
                    with torch.autocast("cuda", enabled=t.config.ICL_CONFIG.use_amp):
                        predictor = t.model.icl_predictor
                        active = predictor.prepare_repr_cache(h[:, :k].clone(), t.y[ids][None])
                        pred = read_context(predictor, active, h[:, k:], t.c)[0].float() / t.clf.softmax_temperature
                    outputs[tag] += pred[:, mapping]
            full = work.Context(t, torch.arange(n, device="cuda")).evaluate()
            outputs["full"] += full.logits[:, mapping]
        if study == "entry":
            for tag in ("col", "append", "both"):
                outputs[tag + "50"] = .5 * outputs[tag] + .5 * scores[k:]
        if study == "mix":
            outputs["old25"] = .75 * outputs["old"] + .25 * outputs["sparse"]
            for mode in ("prior", "old", "write"):
                outputs[mode + "_rich"] = .4 * outputs[mode] + .2 * outputs["sparse"] + .4 * scores[k:]
                outputs[mode + "_even"] = .5 * outputs[mode] + .25 * outputs["sparse"] + .25 * scores[k:]
        outputs["shallow"] = scores[k:]
        outputs["cat"] = torch.as_tensor(query[..., 0], device="cuda")
        for mode in ("prior", "write"):
            for w in (.25, .5, .75, .9):
                outputs[f"{mode}{int(w*100)}"] = (1-w) * outputs[mode] + w * scores[k:]
        outputs["code75"] = .25 * outputs["write"] + .75 * outputs["digit"]
        for mode in ("prior", "write"):
            for w in (.5, .75):
                prob = (1-w) * outputs[mode].softmax(1) + w * scores[k:].softmax(1)
                outputs[f"p{mode}{int(w*100)}"] = prob.log()
            outputs["joint_" + mode] = scores[k:] + .4 * (outputs[mode] - outputs["digit"])
            outputs["soft_" + mode] = .4 * outputs[mode] + .4 * scores[k:] + .2 * outputs["cat"]
        yield dict(seed=trial, assigned=raw.key, k=k, weights=weights, **costs), outputs


# ---- Generate an inner holdout with fixed seed. Skip classes absent from the inner fit.
@torch.no_grad()
def _split(task: dict, batch: tuple, study: str) -> dict:
    _, x, y, _, _, tr, _ = batch
    name, suite = task["dataset"], task["suite"]
    train, test = bench._split(len(y), y, int(len(y) * .8), 541)
    test = test[np.isin(y[test], y[train])]
    x, y, q, truth, tr, te = x.iloc[train], y[train], x.iloc[test], y[test], tr[train], tr[test]
    split = "inner"
    classes, labels = np.unique(y, return_inverse=True)
    views = _views(x, y, q, classes)
    rows = []
    for record, outputs in _predict(views, torch.as_tensor(labels, device="cuda"), len(classes), name, split, study):
        metrics = {}
        for key, logits in outputs.items():
            prob = logits.softmax(1).cpu().numpy()
            actual = np.searchsorted(classes, truth)
            metrics[key] = dict(acc=float((prob.argmax(1) == actual).mean()),
                                logloss=float(-np.log(prob[np.arange(len(q)), actual].clip(1.e-15)).mean()))
        rows.append(dict(**record, metrics=metrics))
    return dict(suite=suite, dataset=name, split=split, n=len(y), q=len(q), c=len(classes), d=x.shape[1],
                row_key=scale._key(suite, name, split, tr, te), rows=rows)


def main() -> None:
    """Run one training-only development study across a shard of datasets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out")
    parser.add_argument("mode", choices=["dev"])
    parser.add_argument("shard", type=int)
    parser.add_argument("shards", type=int)
    args = parser.parse_args()
    study = os.environ.get("RARS_STUDY", "mix")
    if study not in ("sampling", "inner2", "entry", "mix"):
        parser.error("Unknown RARS_STUDY")
    warnings.filterwarnings("once")
    torch.set_num_threads(2)
    dest = ROOT / "results" / args.out
    tasks = paper._tasks(None) + paper._tasks(TALENT)
    with _bounded(), (dest / f"part_{args.shard}.jsonl").open("x") as fp:
        for i, task in enumerate(tasks):
            if i % args.shards != args.shard or (study == "entry" and task["size"] > 24000):
                continue
            suite = task["suite"]
            bench.BENCH = ARENA if suite == "tabarena" else str(TALENT.parent.parent)
            cfg = argparse.Namespace(suite=suite, train_cap=0, query_cap=0, tabarena_repeats=1)
            result = _split(task, next(scale._tables(cfg, task)), study)
            fp.write(json.dumps(result, allow_nan=False) + "\n")
            fp.flush()


if __name__ == "__main__":
    main()
