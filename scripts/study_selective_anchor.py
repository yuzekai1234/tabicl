"""One frozen view and one deep context, counting the support rows actually updated.

Run on the A800 deployment. Use a fresh name, e.g.
    GPUS=0,1,2,3,4,5,6,7 RUNNER=study_selective_anchor bash scripts/study_selective.sh a83_one
    python scripts/study_selective_anchor.py --name a83_one --summary st83_one

Evaluate 1/4 and 1/2 support budgets, plus 1/8 as a stress test. The full
reference shares its encoder with several controls. This saves evaluation
time and is unsuitable for timing. Record layer calls for each distinct
forward including those later re-used by output-only corrections.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import re

import numpy as np
import pandas as pd
import torch
from torch import Tensor

import eval_clf as bench
import study_selective_evidence as setup
from study_selective import OFFICIAL, RESULTS, _evaluate, _summarize
from tabicl import TabICLClassifier
from tabicl._model._anchor_selection import SELECTORS, select_anchors, support_bank
from tabicl._model._reader import ResidualReader
from tabicl._model._routed_evidence import Visibility
from tabicl._model._routed_search import nearest_keys, score_cells
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows
from tabicl._model.learning import ICLearning


# ---- Actual layer calls and immutable identities
BASE = Path("/data/yzk/tableicl/checkpoints/rars")
READER = BASE / "a16_long/step-128.ckpt"
IDENTITY = ["dataset", "split", "profile", "trial", "strategy", "policy"]
CONTROLS = ("subset", "global", "delta", "subset_pool", "global_pool", "global_omitted")


class DeepLedger:
    """Accumulate actual executions over layers, views and context batches.

    The standard joint forward supplies train_size, containing any summary
    tokens as well. This ledger rejects ambiguous cache or cross-only calls
    instead of silently assuming that the cost vanished.
    """

    def __init__(self, predictor: ICLearning):
        self.predictor = predictor

    def measure(self, fn: Callable, extra: int = 0) -> tuple[Tensor, dict]:
        """Record execution totals, counting all batch elements as distinct slots."""
        blocks = self.predictor.tf_icl.blocks
        if not blocks or extra < 0:
            raise ValueError("Invalid layer count or number of summary tokens")
        depth = len(blocks)
        stats = {key: [0] * depth for key in ("calls", "support", "summary", "query", "pairs", "query_pairs")}

        def observe(i: int) -> Callable:
            def hook(module, args, kwargs):
                q = args[0] if args else kwargs["q"]
                k = kwargs.get("train_size")
                if k is None or not 0 <= extra <= k <= q.size(-2):
                    raise ValueError("Expected self-attention with explicitly visible support count")
                b, rows = math.prod(q.shape[:-2]), q.size(-2) - k
                stats["calls"][i] += b
                stats["support"][i] += b * (k - extra)
                stats["summary"][i] += b * extra
                stats["query"][i] += b * rows
                stats["pairs"][i] += b * k * k
                stats["query_pairs"][i] += b * rows * k
            return hook

        with ExitStack() as stack:
            for i, block in enumerate(blocks):
                handle = block.register_forward_pre_hook(observe(i), with_kwargs=True)
                stack.callback(handle.remove)
            result = fn()
        if min(stats["calls"]) < 1:
            raise ValueError("Expected an observed update at every block")
        return result, stats


def _signature(ids: Tensor) -> str:
    return hashlib.sha256(np.asarray(ids.cpu(), dtype="<i8").tobytes()).hexdigest()


def _reader(device: torch.device, filename: Path = READER) -> ResidualReader:
    state = torch.load(filename, map_location="cpu", weights_only=True)
    if state["selective"]["mode"] != "reader_delta":
        raise ValueError("Expected the original difference reader")
    if state["selective"]["teacher_sha256"] != hashlib.sha256(OFFICIAL.read_bytes()).hexdigest():
        raise ValueError("The reader was trained with a different teacher")
    module = ResidualReader(**state["reader"]["config"])
    module.load_state_dict(state["reader"]["state_dict"])
    return module.to(device).eval()


# ---- Data and one-context controls
@dataclass
class View:
    """One target-aware, training-only column statistic per feature group."""

    clf: TabICLClassifier
    x: Tensor
    y: Tensor
    order: np.ndarray
    keys: Tensor
    support: Tensor
    queries: Tensor
    near: Tensor
    bank: Tensor
    precision: str

    @property
    def predictor(self) -> ICLearning:
        """Return the shared backbone."""
        return self.clf.model_.icl_predictor

    @classmethod
    def make(cls, batch: tuple, args: argparse.Namespace) -> View:
        """Build a full row memory. No query labels enter this function."""
        clf, x, y, order = setup._features(batch, args.seed, args.encoder != "fp32")
        n = len(y)
        rows = tiled_rows(clf.model_, x[None], y[None], clf.inference_config_, args.encoder)
        keys, query = rows[:, :n], rows[:, n:]
        with torch.autocast(x.device.type, enabled=args.encoder != "fp32"):
            support = clf.model_.icl_predictor.prepare_repr_cache(keys.clone(), y[None])
        memory = support_bank(x[:n], y, clf.n_classes_, args.seed)
        z = ((x[n:] - memory.mean) / memory.scale).clamp(-6, 6)
        nearest = nearest_keys(memory.bank, z, 32, score_cells(memory.bank))
        return cls(clf, x, y, order, keys, support, query, nearest, memory.bank, args.encoder)

    def proba(self, logits: Tensor) -> np.ndarray:
        """Restore the original label order after scaling by the common temperature."""
        return logits[0].softmax(-1).cpu().numpy()[:, self.order]

    def deep(self, support: Tensor, query: Tensor | None = None) -> Tensor:
        """Forward a single context with an explicit count of visible labels."""
        query = self.queries if query is None else query
        with torch.autocast(self.x.device.type, enabled=self.precision != "fp32"):
            logits = read_context(self.predictor, support, query, self.clf.n_classes_)
        return logits / self.clf.softmax_temperature

    def delta(self, reader: ResidualReader, ids: Tensor) -> Tensor:
        """Call the previous reader on exactly the same K support IDs."""
        with torch.autocast(self.x.device.type, enabled=self.precision != "fp32"):
            raw = reader(self.predictor, self.support, self.keys, self.queries, ids[None])
        return raw[:, :, :self.clf.n_classes_].float() / self.clf.softmax_temperature

    def compact(self, ids: Tensor) -> Tensor:
        """Recompute target-aware columns using only the K deep rows."""
        x = torch.cat((self.x[ids], self.x[len(self.y):]))
        return setup._predict(self.clf, x, self.y[ids], self.precision)[None]

    def select(self, k: int, seed: int, selection: str) -> Tensor:
        """Return identical class quotas regardless of which rows compete for them."""
        return select_anchors(self.bank, self.y, self.clf.n_classes_, k, seed, selection)

    def evidence(self, ids: Tensor) -> Visibility:
        """Compute the same evidence for all paired corrections."""
        return Visibility.from_neighbors(
            self.near, self.y, self.clf.n_classes_, ids[None], self.x.new_ones(len(self.near), 1)
        )


def _controls(
    view: View, ids: Tensor, ledger: DeepLedger, reader: ResidualReader | None, args: argparse.Namespace, seed: int,
) -> Iterator[tuple]:
    """Do not execute a second deep forward for output-only correction."""
    evidence = view.evidence(ids)
    for tag, fn in (
        ("subset", lambda: view.compact(ids)),
        ("global", lambda: view.deep(view.support[:, ids])),
        ("delta", lambda: view.delta(reader, ids)),
    ):
        score, costs = ledger.measure(fn)
        yield tag, score, costs, {}
        if tag != "delta":
            yield tag + "_pool", evidence.correction(score[0], "pool", .15)[None], costs, {}
        if tag == "global":
            yield tag + "_omitted", evidence.correction(score[0], "dropped_log", .5)[None], costs, {}


# ---- Matched support IDs and explicit update counts
def _path(args: argparse.Namespace) -> Path:
    return RESULTS / args.name / f"trace_{args.shard:02d}.jsonl"


def _trace(fp, metadata: dict, costs: dict, signature: str, extra: dict) -> None:
    identity = {key: metadata[key] for key in IDENTITY}
    fp.write(json.dumps(dict(**identity, indices=signature, **costs, **extra)) + "\n")
    fp.flush()


@torch.no_grad()
def _outputs(
    args: argparse.Namespace,
    batch: tuple,
    trials: list[int],
    methods: Callable = _controls,
    factory: Callable = lambda a, device: _reader(device),
    choose: Callable | None = None,
) -> Iterator[tuple]:
    """An optional suite of learned methods uses this exact selection and evaluator."""
    view = View.make(batch, args)
    x, y, c = view.x, view.y, view.clf.n_classes_
    n = len(y)
    ledger = DeepLedger(view.predictor)
    learned = factory(args, x.device)
    base = setup._base(batch, c)
    name, split = batch[:2]
    with _path(args).open("a") as fp:
        if args.sample_seeds[0] in trials:
            dense, costs = ledger.measure(lambda: view.deep(view.support))
            meta = setup._meta(base)
            _trace(fp, meta, costs, _signature(torch.arange(n)), {})
            yield meta, view.proba(dense), view.clf.classes_
        jobs = list(itertools.product(args.profiles, trials))
        random.Random(bench._seed(name, split, "single")).shuffle(jobs)
        for profile, trial in jobs:
            k = math.ceil(n / int(profile.split("/")[1]))
            seed = bench._seed(name, split, trial)
            for selection in args.selectors:
                if choose is None:
                    ids = view.select(k, seed, selection)
                else:
                    ids = choose(view, k, seed, selection, args)
                if ids.numel() != k or ids.unique().numel() != k:
                    raise ValueError("Incorrect number of distinct supports")
                masks = view.x.new_ones(len(view.near), 1)
                info = setup._stats(base, trial, profile, ids[None], y, masks)
                signature = _signature(ids)
                for tag, values, costs, extra in methods(view, ids, ledger, learned, args, seed):
                    meta = info | dict(strategy=selection + "_" + tag, policy="single")
                    _trace(fp, meta, costs, signature, extra)
                    yield meta, view.proba(values), view.clf.classes_
            print(name, trial, profile, flush=True)


def evaluate(args: argparse.Namespace, methods: tuple, outputs: Callable, files: tuple[Path, ...]) -> None:
    """Write fresh worker outputs and validate study flags."""
    if (not re.fullmatch("[a-zA-Z0-9_-]+", args.name) or not 0 <= args.shard < args.shards
            or min(args.max_train, args.max_test) < 0
            or any(len(set(v)) != len(v) for v in (args.profiles, args.selectors, methods, args.sample_seeds))
            or any(not re.fullmatch(r"1/(2|4|8|16)", s) for s in args.profiles)):
        raise ValueError("Invalid single-context study")
    args.datasets, args.suite, args.max_features, args.min_train = "", "longdev", 0, 16384
    args.max_train, args.max_test = args.max_train or None, args.max_test or None
    if getattr(args, "small_validation", False):
        if args.balance_jobs or args.max_train is not None:
            raise ValueError("Small validation uses complete two-fold assignments, capped at 8192 rows")
        meta = pd.read_csv(RESULTS / "a53_catalog" / "tables.csv")
        small = meta[(meta.suite == "val") & meta.native_classes & meta.support.between(513, 8192)]
        if len(small) != 28 or small.dataset.str.contains(",").any():
            raise ValueError("Expected the original 28 development tables")
        args.datasets, args.suite, args.n_splits = ",".join(sorted(small.dataset)), "val", 2
        args.max_train, args.min_train = 8192, 513
    args.strategies = [f"{s}_{t}" for s in args.selectors for t in methods]
    args.policies = ["single"]
    path = _path(args)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=False)
    _evaluate(args, outputs, (Path(setup.__file__), Path(__file__), *files))


def _verify(record: dict, n: int, q: int, k: int) -> dict:
    """Reject missing layers, uncounted summaries and repeated calls."""
    layers = len(record["calls"])
    probes = record.get("probes", 0)
    probes = 0 if pd.isna(probes) else int(probes)
    if not 0 <= probes <= n - k:
        raise ValueError("Calibration probes must come from outside the K deep slots")
    for key, expected in (
        ("calls", 1), ("support", k), ("summary", 0), ("query", q + probes),
        ("pairs", k * k), ("query_pairs", (q + probes) * k),
    ):
        if not layers or record[key] != [expected] * layers:
            raise ValueError(f"Layer count mismatch: {key} in {record['strategy']}")
    return dict(
        layers=layers, updates=sum(record["support"]), summaries=sum(record["summary"]),
        calls=sum(record["calls"]), query_updates=sum(record["query"]),
        fraction=sum(record["support"]) / (layers * n),
        calibration_updates=probes * layers, state_ratio=(k + q + probes) / (n + q),
        total_pairs=(k + q + probes) * k / ((n + q) * n),
        pair_ratio=sum(record["pairs"]) / (layers * n * n),
        query_ratio=sum(record["query_pairs"]) / (layers * n * q),
    )


def summarize(name: str, out: str, verify: Callable = _verify) -> None:
    """Jointly validate every score and measured per-layer trace before reporting."""
    if not all(re.fullmatch("[a-zA-Z0-9_-]+", v) for v in (name, out)):
        raise ValueError("Invalid study name")
    root = RESULTS / name
    data = pd.concat([pd.read_csv(p) for p in sorted(root.glob("study_*.csv"))], ignore_index=True)
    rows = [json.loads(line) for p in sorted(root.glob("trace_*.jsonl")) for line in p.read_text().splitlines()]
    trace = pd.DataFrame(rows)
    paired = data.merge(trace, how="outer", on=IDENTITY, validate="one_to_one", indicator=True)
    if not (paired._merge == "both").all():
        raise ValueError("Missing costs or scores")
    work = []
    for record in paired.to_dict("records"):
        stats = verify(record, record["n"], record["q"], record["k"])
        keys = {k: record[k] for k in (*IDENTITY, "n", "k", "q", "indices")}
        work.append(keys | stats)
    measured = pd.DataFrame(work)
    measured["selector"] = measured.strategy.str.split("_", n=1).str[0]
    compare = measured.groupby(["dataset", "split", "profile", "trial", "selector"])
    if ((compare["indices"].nunique() != 1).any()
            or not measured.indices.str.fullmatch("[a-f0-9]{64}").all()):
        raise ValueError("Support identity changed across methods")
    _summarize(name, out)
    measured.to_csv(RESULTS / out / "costs.csv", index=False, mode="x")
    print("Checked", len(measured), "layer traces", sorted(measured.layers.unique()))


def parser(selectors: tuple = SELECTORS) -> argparse.ArgumentParser:
    """Set common single-context budgets and seed defaults."""
    p = setup._parser()
    p.set_defaults(profiles=["1/4", "1/2", "1/8"], policies=["single"])
    p.add_argument("--selectors", choices=selectors, nargs="+", default=["sample", "impact"])
    p.add_argument("--small_validation", action="store_true", help="Stress on the original small development tasks")
    p.add_argument("--summary")
    return p


def main() -> None:
    """Run a shard or summarize a completed set."""
    args = parser().parse_args()
    if args.summary:
        summarize(args.name, args.summary)
        return
    evaluate(args, CONTROLS, _outputs, (READER,))


if __name__ == "__main__":
    main()
