"""Train-only RARS research data and cache. Use on A800 via run_rars_lab.sh.

    bash scripts/run_rars_lab.sh panel01 12 cache --holdout 541

The cached tensors are private intermediates for paired intervention studies,
never inputs to a standalone deployment or to evaluation on official test rows.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import torch
from torch import Tensor

import compare_selective_paper as paper
from compare_selective_paper import work, bench, scale, _bounded
from _rars_thin import thin
from tabicl._model._selective import read_context


# ---- Training-only tasks
ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "write"
TALENT = Path("/data/yzk/tabicl/_tmp_scripts/paper250115/talent/data")
ARENA = Path(bench.BENCH)


def train_rows(task: dict) -> tuple[pd.DataFrame, np.ndarray]:
    """Access the training portion only, without loading TALENT test or validation."""
    name = task["dataset"]
    if task["suite"] == "talent":
        bench.BENCH = str(TALENT.parent.parent)
        return bench._load_talent(name, "train")
    stem = ARENA / "tabarena" / f"{int(task['openml'])}_{name}"
    folds = json.loads(Path(f"{stem}_splits.json").read_text())["splits"]
    first = next(f for f in folds if f["repeat"] == 0 and f["fold"] == 0)
    train = pd.read_parquet(f"{stem}.parquet").iloc[first["train"]]
    return train.drop(columns=bench.TARGET), train[bench.TARGET].astype(str).to_numpy()


def views(x: pd.DataFrame, y: np.ndarray, q: pd.DataFrame, classes: np.ndarray) -> list[tuple]:
    """The same class ordering and shared random code as the paper protocol."""
    c = len(classes)
    index = np.searchsorted(classes, y)
    digits = [np.arange(c)]
    if c > 10:
        code = np.random.default_rng(42).permutation(c)
        radix = int(np.ceil(np.sqrt(c)))
        digits = [code // radix, code % radix]
    result = []
    for digit in digits:
        target = y if c <= 10 else digit[index].astype(str)
        t = work.Table(("fit", x, target, q, np.repeat(target[0], len(q))))
        order = t.order if c <= 10 else t.order[np.searchsorted(t.clf.classes_, digit.astype(str))]
        mapping = torch.as_tensor(order, device=t.x.device, dtype=torch.long)
        if not torch.equal(t.y.long(), mapping[index]):
            raise ValueError("Incorrect label map")
        result.append((t, mapping))
    return result


def sample(x: Tensor, labels: Tensor, seed: int) -> tuple[Tensor, Tensor, int]:
    """Independent of query rows and of the base-10 output encoding."""
    n = len(x)
    proxy = argparse.Namespace(x=x, y=labels, c=int(labels.max()) + 1)
    base, select = work._select(proxy, (n + 3) // 4, seed, True)
    ids, swap = thin(x, labels, base, seed)
    return ids, base, swap + select["total"].get("matmul", 0)


def make_cache(task: dict, holdout: int, trial: int, cap: int) -> dict:
    """One official train split reduced to a new, self-contained internal task."""
    x, y = train_rows(task)
    tr, va = bench._split(len(y), y, int(.8 * len(y)), holdout)
    va = va[np.isin(y[va], y[tr])]
    va = bench._subsample(va, y, cap or None, 412)
    classes, index = np.unique(y[tr], return_inverse=True)
    pairs = views(x.iloc[tr], y[tr], x.iloc[va], classes)
    t0 = pairs[0][0]
    labels = torch.as_tensor(index, device=t0.x.device)
    seed = bench._seed(task["dataset"], "inner", trial)
    ids, base, swap = sample(t0.x, labels, seed)
    items = []
    for t, mapping in pairs:
        ctx = work.Context(t, ids)
        raw = ctx.evaluate()
        full = work.Context(t, torch.arange(len(labels), device="cuda")).evaluate()
        items.append(dict(mapping=mapping, y=t.y, hidden=ctx.hidden, active=ctx.active, raw=raw.logits,
                          full=full.logits, neural=sum(raw.cost.values()), reference=sum(full.cost.values())))
    key = scale._key(task["suite"], task["dataset"], str(holdout), tr, va)
    meta = dict(suite=task["suite"], dataset=task["dataset"], n=len(tr), q=len(va), k=len(ids),
                c=len(classes), d=t0.x.shape[1], seed=seed, trial=trial, holdout=holdout, key=key,
                assigned=work._hash(ids), cost=swap)
    return dict(meta=meta, x=t0.x, query=t0.query, labels=labels, ids=ids, base=base, views=items,
                actual=torch.as_tensor(np.searchsorted(classes, y[va]), device="cuda"))


# ---- Read-only paired-intervention context
@dataclass
class View:
    """An ordered copy of one native pre-ICL sequence and its label projection."""

    pred: torch.nn.Module
    temperature: float
    c: int
    y: Tensor
    mapping: Tensor
    h: Tensor
    active: Tensor
    k: int

    def forward(self, change: Tensor | None = None) -> Tensor:
        """Decode exactly once, with no prior correction or auxiliary output."""
        a, q = self.active, self.h[:, self.k:]
        with torch.autocast("cuda"):
            if change is not None:
                a = (a.float() + change[:, :self.k]).to(a.dtype)
                q = (q.float() + change[:, self.k:]).to(q.dtype)
            return read_context(self.pred, a, q, self.c)[0].float() / self.temperature

    def project(self, prob: Tensor) -> Tensor:
        """Reduce a joint distribution to the requested digit, or apply the native permutation."""
        return prob.new_zeros(len(prob), self.c).index_add_(1, self.mapping, prob)


def unpack(data: dict, model, temperature: float) -> Iterator[View]:
    """Share only the frozen weights across internal tasks."""
    for r in data["views"]:
        yield View(model.icl_predictor, temperature, r["raw"].shape[1], r["y"], r["mapping"],
                   r["hidden"], r["active"], len(data["ids"]))


def metrics(output: dict[str, Tensor], y: Tensor) -> dict:
    """Metrics for pre-specified arms, computed after generating predictions."""
    result = {}
    for name, z in output.items():
        if z.ndim != 2 or len(z) != len(y) or not torch.isfinite(z).all():
            raise ValueError(("Invalid prediction", name))
        lp = z.float().log_softmax(-1)
        acc = float((z.argmax(1) == y).double().mean())
        auc = None
        if z.shape[1] == 2:
            prob = z.double().softmax(1)[:, 1]
            neg, pos = prob[y == 0].sort().values, prob[y == 1]
            if pos.numel() and neg.numel():
                ranks = torch.searchsorted(neg, pos) + torch.searchsorted(neg, pos, right=True)
                auc = float(ranks.double().mean() / (2 * len(neg)))
        result[name] = [acc, float(-lp.gather(1, y[:, None]).double().mean()), auc]
    return result


def frozen() -> tuple:
    """Load the official classifier without fitting to a benchmark outcome."""
    x = pd.DataFrame(np.random.default_rng(51).normal(size=(400, 6)))
    y = (np.arange(400) % 2).astype(str)
    t = work.Table(("dummy", x, y, x.iloc[:4], y[:4]))
    if not t.config.ICL_CONFIG.use_amp or t.model.training:
        raise ValueError("Unexpected execution policy")
    return t.model, t.clf.softmax_temperature


# ---- Scheduling for exploratory studies
def tickets(folder: Path, count: int) -> Iterator[int]:
    """Use exclusive ticket files so expensive tasks are interleaved across all workers."""
    for i in range(count):
        try:
            (folder / "tickets" / str(i)).touch(exist_ok=False)
        except FileExistsError:
            continue
        yield i


@contextmanager
def large_fit(meta: dict) -> Iterator[None]:
    """Avoid scheduling multiple high-cardinality Newton systems on the same physical GPU."""
    if meta["n"] * meta["c"] < 1_000_000:
        yield
        return
    import fcntl

    physical = os.environ["CUDA_VISIBLE_DEVICES"]
    with (RUNS / f".dense_{physical}.lock").open("a") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX)
        try:
            yield
        finally:
            torch.cuda.empty_cache()
            fcntl.flock(fp, fcntl.LOCK_UN)


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("worker", type=int)
    parser.add_argument("mode")
    parser.add_argument("--holdout", type=int, default=541)
    parser.add_argument("--trial", type=int, default=17)
    parser.add_argument("--cap", type=int, default=0)
    parser.add_argument("--panel", default="panel01")
    parser.add_argument("--evidence", default="bank1")
    parser.add_argument("--source", nargs="+", default=["joint"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--indices", nargs="*", type=int, default=[])
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--args", nargs="*", default=[])
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    """Run workers only in the isolated A800 deployment."""
    args = parse()
    torch.set_num_threads(2)
    warnings.filterwarnings("once")
    out = RUNS / args.name
    tasks = sorted(paper._tasks(None) + paper._tasks(TALENT), key=lambda t: -t["size"])
    if len(tasks) != 238:
        raise ValueError("Unexpected training catalog")
    model = None
    if args.mode not in ("cache",):
        import _rars_studies as studies
        model, temp = frozen()
    with _bounded(), (out / f"part_{args.worker}.jsonl").open("x") as log:
        count = args.limit or len(tasks)
        for slot in tickets(out, len(args.indices) or count):
            i = args.indices[slot] if args.indices else (slot + args.offset) % count
            task = tasks[i]
            print("begin", i, task["dataset"], flush=True)
            start = time.monotonic()
            try:
                if args.mode == "cache":
                    data = make_cache(task, args.holdout, args.trial, args.cap)
                    torch.save(data, out / f"{i}.pt")
                    row = data["meta"]
                else:
                    data = torch.load(RUNS / args.panel / f"{i}.pt", weights_only=True, map_location="cuda")
                    if data["meta"]["dataset"] != task["dataset"]:
                        raise ValueError("Task mismatch")
                    with large_fit(data["meta"]):
                        row = studies.run(args, i, data, model, temp)
                line = json.dumps(dict(id=i, elapsed=time.monotonic()-start, **row), allow_nan=False)
            except Exception as exc:
                traceback.print_exc()
                line = json.dumps(dict(id=i, dataset=task["dataset"], error=str(exc)))
            log.write(line + "\n")
            log.flush()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
