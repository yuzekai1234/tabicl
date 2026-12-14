"""Train-only support matching diagnostics on A800. Run after activating tabicl.

    RARS_RUNNER=study_rars_kernel bash scripts/run_rars_joint.sh kernel dev 4

For each inner holdout compare mean-only, linear+RBF, higher-frequency
and supervised residual matching on the same initial stratified sample.
No shallow messages are added to ICL in this selection experiment.
"""

from __future__ import annotations

import argparse
import json
import warnings

import numpy as np
import torch
from torch import Tensor

from study_rars_joint import ARENA, TALENT, ROOT, bench, paper, scale, work, _bounded, _views
from _rars_thin import thin


# ---- Different feature maps under a common greedy exchange schedule
def _maps(x: Tensor, y: Tensor, seed: int) -> dict[str, np.ndarray]:
    z = ((x - x.mean(0)) / x.std(0).clamp_min(.01)).clamp(-3., 3.) / x.shape[1]**.5
    gen = torch.Generator(device=x.device).manual_seed(seed)
    v = z @ torch.randn(z.shape[1], 128, device=x.device, generator=gen)
    base = torch.cat((v, v.sin(), v.cos()), dim=1)
    wave = torch.cat((v, (3*v).sin(), (3*v).cos()), dim=1)
    # Gradient of a one-vs-rest logistic loss at a ridge surrogate, within each class.
    centered = base - base.mean(0)
    labels = torch.nn.functional.one_hot(y).float()
    gram = centered.T @ centered
    gram.diagonal().add_(gram.diagonal().mean().clamp_min(1.) * .2)
    fit = centered @ torch.linalg.solve(gram, centered.T @ labels) + labels.mean(0)
    error = (1 - fit.gather(1, y[:, None])).clamp(.05, 1.5)
    return {k: a.cpu().numpy() for k, a in dict(linear=v, wave=wave, gradient=base*error).items()}


def _exchange(features: np.ndarray, labels: Tensor, base: Tensor, seed: int) -> Tensor:
    y, init = labels.cpu().numpy(), base.cpu().numpy()
    rng = np.random.default_rng(seed)
    out = []
    for cls in np.unique(y):
        rows = np.where(y == cls)[0]
        active = init[y[init] == cls].copy()
        if len(active) == 0:
            continue
        pool = np.setdiff1d(rows, active)
        target = features[rows].mean(0) * len(active)
        error = features[active].sum(0) - target
        for _ in range(6):
            rng.shuffle(active)
            rng.shuffle(pool)
            for i in range(min(len(active), len(pool))):
                diff = features[pool[i]] - features[active[i]]
                if diff @ (2 * error + diff) < 0:
                    active[i], pool[i] = pool[i], active[i]
                    error += diff
        out.extend(active)
    result = torch.as_tensor(sorted(out), device=labels.device)
    assert result.unique().numel() == len(base)
    assert torch.equal(labels[result].sort().values, labels[base].sort().values)
    return result


# ---- Same inner split as the main development studies
@torch.no_grad()
def _study(task: dict, batch: tuple) -> dict:
    _, x, y, _, _, tr, _ = batch
    name, suite = task["dataset"], task["suite"]
    train, test = bench._split(len(y), y, int(len(y) * .8), 541)
    test = test[np.isin(y[test], y[train])]
    classes, index = np.unique(y[train], return_inverse=True)
    views = _views(x.iloc[train], y[train], x.iloc[test], classes)
    table, c = views[0][0], len(classes)
    labels = torch.as_tensor(index, device="cuda")
    n, k = len(labels), (len(labels) + 3) // 4
    audit = np.searchsorted(classes, y[test])
    rows = []
    for trial in paper.SEEDS:
        seed = bench._seed(name, "inner", trial)
        proxy = table if c <= 10 else argparse.Namespace(x=table.x, y=labels, c=c)
        pure, _ = work._select(proxy, k, seed, True)
        support = {key: _exchange(z, labels, pure, seed) for key, z in _maps(table.x, labels, seed).items()}
        support["thin"], _ = thin(table.x, labels, pure, seed)
        scores = {}
        for arm, ids in support.items():
            logits = sum(work.Context(t, ids).evaluate().logits[:, mapping] for t, mapping in views)
            p = logits.softmax(1).cpu().numpy()
            scores[arm] = dict(acc=float((p.argmax(1) == audit).mean()),
                               logloss=float(-np.log(p[np.arange(len(p)), audit].clip(1.e-15)).mean()))
        rows.append(dict(seed=trial, k=k, metrics=scores))
    return dict(suite=suite, dataset=name, split="inner", n=n, q=len(test), c=c, rows=rows,
                row_key=scale._key(suite, name, "inner", tr[train], tr[test]))


def main() -> None:
    """Run a shard of the support-only ablation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out")
    parser.add_argument("mode", choices=["dev"])
    parser.add_argument("shard", type=int)
    parser.add_argument("shards", type=int)
    args = parser.parse_args()
    warnings.filterwarnings("once")
    torch.set_num_threads(2)
    dest = ROOT / "results" / args.out
    tasks = paper._tasks(None) + paper._tasks(TALENT)
    with _bounded(), (dest / f"part_{args.shard}.jsonl").open("x") as fp:
        for i, task in enumerate(tasks):
            if i % args.shards != args.shard:
                continue
            suite = task["suite"]
            bench.BENCH = ARENA if suite == "tabarena" else str(TALENT.parent.parent)
            cfg = argparse.Namespace(suite=suite, train_cap=0, query_cap=0, tabarena_repeats=1)
            result = _study(task, next(scale._tables(cfg, task)))
            fp.write(json.dumps(result, allow_nan=False) + "\n")
            fp.flush()


if __name__ == "__main__":
    main()
