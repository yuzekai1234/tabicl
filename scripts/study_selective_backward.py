"""Single-table backward cost of one real support context and a shallow memory.

A800 in tabicl:
    RUNNER=study_selective_backward GPUS=3 bash scripts/study_selective.sh a255_train
    python scripts/study_selective_backward.py --name a255_train --summary train_255

Use synthetic tensors, the official classifier in train mode, BF16 autocast
and no optimizer update. No tables, parameter gradients or weights are saved.
Compare a dense step with the same K IDs alone, and with the deployed shallow
read, side features, prevalence adjustment and 0.25 logit blend. The expensive
network learns through all three modules. The shallow scores and group features
use no neural weights and may be prepared once for an unchanged table, label
split and random draw. Rebuilding this cache every step is measured directly.

The regularized read and right inverse are refitted on the current neural
states even for cached runs. Compare a constant displacement (straight-through)
with full differentiation of both linear solves. Timing excludes task generation,
I/O, preprocessing, host transfer, optimizer and inter-GPU communication. This is
a compute experiment, not an accuracy or a time-to-accuracy estimate.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import gc
import hashlib
import itertools
import json
from pathlib import Path
import random
import re
import time
from types import SimpleNamespace

import pandas as pd
import torch
from torch import Tensor
from torch.nn import functional as F

from benchmark_selective_train import _measure
from eval_selective import OFFICIAL, RESULTS
from tabicl._model._anchor_posterior import RowMessage
from tabicl._model.tabicl import TabICL
from tabicl.selective import AnchorClassifier


# ---- Full gradients through the analytic projection
METHODS = ("full", "subset", "detached", "cached", "rebuild")


def _delta(train: Tensor, scores: Tensor, target: Tensor, observed: Tensor) -> Tensor:
    """Autograd-safe identity-metric fit with the published regularizers."""
    with torch.autocast(train.device.type, enabled=False):
        train = train.float()
        center, offset = train.mean(0), scores.float().mean(0)
        x = train - center
        cov = x.T @ x
        energy = cov.diagonal().mean()
        noise = (8. * torch.finfo(train.dtype).eps) ** 2 * center.square().mean() * len(x)
        eye = torch.eye(len(cov), device=x.device)
        matrix = cov + eye * energy.clamp_min(1e-5)
        read = torch.linalg.solve_ex(matrix, x.T @ (scores.float() - offset)).result
        read = torch.where(energy > noise, read, 0.)
        gram = read.T @ read
        scale = .1 * gram.diagonal().mean().clamp_min(1e-6)
        gram = gram + torch.eye(len(gram), device=x.device) * scale
        back = torch.linalg.solve_ex(gram, read.T).result
        return ((observed.float() - offset) - (target.float() - center) @ read) @ back


def _write(hidden: Tensor, message: RowMessage, detached: bool) -> Tensor:
    """Use the same support folds in the two gradient modes."""
    k, z, order = message.active, message.scores, message.fold_order
    if hidden.shape[:2] != (1, len(z)) or not 2 <= k < len(z) or order is None or order.shape != (k,):
        raise ValueError("Need a single support prefix, two calibration folds and queries")
    if detached:
        return message(hidden)
    h = hidden[0]
    delta = torch.empty_like(h, dtype=torch.float32)
    for part in order.tensor_split(2):
        x, s = h[part], z[part]
        delta[part] = _delta(x, s, x, s)
    delta[k:] = _delta(h[:k], z[:k], h[k:], z[k:])
    return message.gain * delta[None]


def _columns(model: TabICL, x: Tensor, y: Tensor, extra: Tensor | None) -> Tensor:
    """Mirror ColEmbedding._train_forward_with_feature_group with optional side columns."""
    col = model.col_embedder
    if extra is None:
        return col(x, y_train=y, embed_with_test=False)
    if not (col.feature_group and col.target_aware and model.training):
        raise ValueError("Expected the grouped target-aware v2 training path")
    groups = torch.cat((col.feature_grouping(x), extra), dim=2)
    if col.reserve_cls_tokens:
        groups = F.pad(groups, (0, 0, col.reserve_cls_tokens, 0), value=-100.)
    labels = y[:, None].expand(-1, groups.size(2), -1)
    out = col._compute_embeddings(groups.transpose(1, 2), y.size(1), labels, False)
    return out.transpose(1, 2)


@dataclass(frozen=True)
class _Inputs:
    ids: Tensor
    scores: Tensor
    order: Tensor
    extra: Tensor
    shift: Tensor

    @property
    def mib(self) -> float:
        return sum(t.untyped_storage().nbytes() for t in vars(self).values()) / 2**20


# ---- The same labels, split and starting weights for every measurement
class _Task:
    def __init__(self, model: TabICL, n: int, d: int, ratio: int, classes: int):
        self.n, self.q, self.k, self.c = n, n // 4, (n + ratio - 1) // ratio, classes
        self.model = model
        rng = torch.Generator(device="cuda").manual_seed(n + 17 * d)
        self.x = torch.randn(n + self.q, d, device="cuda", generator=rng)
        weight = torch.randn(d, self.c, device="cuda", generator=rng)
        labels = (self.x @ weight).argmax(-1)
        self.y, self.targets = labels[:n].float(), labels[n:]
        if self.y.unique().numel() != classes:
            raise ValueError("Synthetic split misses a class")
        self.engine = SimpleNamespace(
            model_=model, device_=self.x.device, n_classes_=classes, n_features_in_=d,
            classes_=tuple(range(classes)), softmax_temperature=.9,
        )
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        self.cache = self._prepare()
        torch.cuda.synchronize()
        self.first_ms = 1000 * (time.perf_counter() - t0)

    @torch.no_grad()
    def _prepare(self) -> _Inputs:
        clf = AnchorClassifier.from_budget(OFFICIAL, self.k, device="cuda:0")
        clf._fit_view(self.engine, "first", self.x[:self.n], self.y)
        rows = torch.cat((self.x[clf.ids_], self.x[self.n:]))
        msg = clf._message(rows, self.k)
        if len(clf.probes_) or msg.fold_order is None or clf.shallow_shift_ is not None:
            raise ValueError("Expected the paired budget recipe")
        return _Inputs(clf.ids_.clone(), msg.scores, msg.fold_order, clf._extra(rows), clf.shift_)

    def _objective(self, method: str) -> Tensor:
        info = self._prepare() if method == "rebuild" else self.cache
        if method == "full":
            x, y = self.x, self.y
        else:
            x, y = torch.cat((self.x[info.ids], self.x[self.n:])), self.y[info.ids]
        write = method not in ("full", "subset")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            cols = _columns(self.model, x[None], y[None], info.extra if write else None)
            h = self.model.row_interactor(cols)
            if write:
                msg = RowMessage(info.scores, self.k, .5, fold_order=info.order)
                delta = _write(h, msg, method == "detached")
                h = (h.float() + delta).to(h.dtype)
            logits = self.model.icl_predictor(h, y[None])[0, :, :self.c].float() / .9
        if write:
            logits = .75 * (logits + info.shift) + .25 * info.scores[self.k:]
        return F.cross_entropy(logits, self.targets)

    def measure(self, method: str) -> dict:
        self.model.zero_grad(set_to_none=True)
        stats = _measure(lambda: self._objective(method), True)
        for name in ("col_embedder", "row_interactor", "icl_predictor"):
            grads = [p.grad for p in getattr(self.model, name).parameters() if p.grad is not None]
            if not grads:
                raise ValueError(f"Missing {name} gradients")
            norm = torch.stack(torch._foreach_norm(grads)).norm()
            if not torch.isfinite(norm) or norm <= 0:
                raise ValueError(f"Invalid {name} gradient")
            stats[name] = float(norm)
        return stats


# ---- Synchronized comparisons, one shape at a time
def _shapes(args: argparse.Namespace) -> list[tuple[int, int]]:
    cells = sorted(itertools.product(args.rows, args.features), key=lambda t: (-t[0] * t[1], -t[0]))
    return [(n, d) for n, d in cells if n * d <= args.max_cells]


def _run(args: argparse.Namespace) -> None:
    out = RESULTS / args.name
    out.mkdir(parents=True, exist_ok=True)
    state = torch.load(OFFICIAL, weights_only=True, map_location="cpu")
    model = TabICL(**state["config"])
    model.load_state_dict(state["state_dict"])
    model.cuda().train()
    torch.manual_seed(42)
    shapes = _shapes(args)[args.shard::args.shards]
    meta = dict(args=vars(args), shapes=shapes, checkpoint=hashlib.sha256(OFFICIAL.read_bytes()).hexdigest(),
                script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), torch=torch.__version__,
                cuda=torch.version.cuda, device=torch.cuda.get_device_name())
    dest = out / f"train_{args.shard:02d}.csv"
    with dest.with_suffix(".json").open("x") as f:
        json.dump(meta, f, default=str, indent=2)
    with dest.open("x", newline="") as f:
        writer = None
        for n, d in shapes:
            model.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            print(n, d, "prepare", flush=True)
            task = _Task(model, n, d, args.ratio, args.classes)
            fields = dict(n=n, k=task.k, q=task.q, d=d, classes=task.c, cache_mib=task.cache.mib,
                          build_ms=task.first_ms, repeats=args.repeats)
            order = random.Random(359 + n + d)
            for rep in range(-args.warmup, args.repeats):
                methods = list(METHODS)
                order.shuffle(methods)
                for pos, method in enumerate(methods):
                    record = dict(**fields, method=method, rep=rep, pos=pos, **task.measure(method))
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(record))
                        writer.writeheader()
                    writer.writerow(record)
                    f.flush()
            del task
            print(n, d, "done", flush=True)


def _summarize(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (n, d), df in frame.loc[frame.rep >= 0].groupby(["n", "d"]):
        meta = ["k", "q", "classes", "repeats", "cache_mib", "build_ms"]
        if df[meta].nunique().ne(1).any():
            raise ValueError("Inconsistent pairing")
        values = df.iloc[0][meta].to_dict()
        repeats = int(values["repeats"])
        if (set(df.method) != set(METHODS) or set(df.rep) != set(range(repeats))
                or len(df) != repeats * len(METHODS) or df.duplicated(["method", "rep"]).any()
                or df.isna().any().any() or not df.total_ms.gt(0).all()):
            raise ValueError("Incomplete backward timings")
        loss = df.pivot(index="rep", columns="method", values="loss")[["cached", "detached", "rebuild"]]
        if (loss.max(axis=1) - loss.min(axis=1)).max() > 5e-4:
            raise ValueError("Forward mismatch between projection paths")
        dense = df.loc[df.method == "full", "total_ms"].median()
        for method in METHODS:
            block = df[df.method == method]
            measure = dict(n=int(n), d=int(d), method=method, **values)
            for key in ("forward_ms", "backward_ms", "total_ms", "extra_mib", "loss",
                        "col_embedder", "row_interactor", "icl_predictor"):
                measure[key] = block[key].median()
            elapsed = measure["total_ms"]
            measure["speedup"] = dense / elapsed
            measure["speedup_4x_reuse"] = dense / (
                elapsed + (values["build_ms"] / 4 if method in ("detached", "cached") else 0)
            )
            rows.append(measure)
    if not rows:
        raise ValueError("No timings to report")
    return pd.DataFrame(rows)


def _report(name: str, summary: str) -> None:
    logs = RESULTS.parents[1] / "logs/selective" / name
    if (logs / "exit_code").read_text().strip() != "0":
        raise ValueError("A worker failed")
    paths = sorted((RESULTS / name).glob("train_*.csv"))
    cfg = [json.loads(p.with_suffix(".json").read_text()) for p in paths]
    args = argparse.Namespace(**cfg[0]["args"])
    if len(paths) != args.shards or len({r["checkpoint"] for r in cfg}) != 1 or len({r["script"] for r in cfg}) != 1:
        raise ValueError("Incompatible training scans")
    table = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    result = _summarize(table)
    if set(zip(result.n, result.d)) != set(_shapes(args)):
        raise ValueError("Missing scheduled shapes")
    dest = RESULTS / summary
    dest.mkdir(exist_ok=False)
    table.to_csv(dest / "tables.csv", mode="x", index=False)
    result.to_csv(dest / "summary.csv", mode="x", index=False)
    print("Checked", len(result), "backward points")


def main() -> None:
    """Benchmark BF16 sweeps without changing any model parameter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--summary")
    parser.add_argument("--rows", type=int, nargs="+", default=[4096, 8192, 16384, 32768])
    parser.add_argument("--features", type=int, nargs="+", default=[10, 50])
    parser.add_argument("--max_cells", type=int, default=850000)
    parser.add_argument("--ratio", type=int, choices=(2, 4, 8), default=4, help="K is ceil(N / ratio).")
    parser.add_argument("--classes", type=int, choices=(2, 3, 5, 10), default=3)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if (not all(re.fullmatch("[A-Za-z0-9_-]+", s) for s in (args.name, args.summary or args.name))
            or min(args.rows) < 2048 or min(args.features) < 3 or min(args.repeats, args.warmup) < 1
            or not 0 <= args.shard < args.shards <= len(_shapes(args))
            or len(_shapes(args)) != len(set(_shapes(args)))):
        parser.error("Invalid shape, repeat count, shard or name")
    if args.summary:
        _report(args.name, args.summary)
    else:
        _run(args)


if __name__ == "__main__":
    main()
