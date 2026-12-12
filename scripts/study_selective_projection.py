"""Compare projected all-row query keys against exactly the same support trajectories.

    RUNNER=study_selective_projection GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a115_query \
        --profiles 1/4 1/2 --sample_seeds 17 71 209 --selectors sample --balance_jobs \
        --max_train 32768 --max_test 4096
    python scripts/study_selective_projection.py --name a115_query --summary st115_query

The full row encoder and K active row identities are fixed. Attention over
omitted rows is allowed for queries only. Reconstructing their read-only
keys still requires a pointwise projection, recorded per layer and excluded
from the number of supports updated by self-attention.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
from tabicl._model._anchor_projection import projected_logits
from tabicl._model.learning import ICLearning


# ---- Measure all calls, including reading the enlarged query bank
METHODS = {
    "global": ("joint", "split"),
    "split": ("all", "split"),
    "first": ("first", "residual"),
    "early": ("early", "residual"),
    "middle": ("middle", "residual"),
    "late": ("late", "residual"),
    "stride": ("stride", "residual"),
    "residual": ("all", "residual"),
    "direct": ("all", "direct"),
    "stale": ("all", "stale"),
    "offset": ("all", "offset"),
}


def _layers(tag: str, depth: int) -> tuple[int, ...]:
    part = depth // 3
    return {
        "joint": (), "first": (0,), "early": tuple(range(part)),
        "middle": tuple(range(part, 2 * part)), "late": tuple(range(2 * part, depth)),
        "stride": tuple(range(0, depth, 3)), "all": tuple(range(depth)),
    }[tag]


def _measure(head: ICLearning, fn: Callable, n: int, k: int, q: int) -> tuple[Tensor, dict]:
    blocks = head.tf_icl.blocks
    depth = len(blocks)
    stats = {name: [0] * depth for name in ("calls", "support", "query", "pairs", "query_pairs", "summary", "extra_keys")}

    def observe(i: int) -> Callable:
        def hook(module, args, kwargs):
            h = args[0] if args else kwargs["q"]
            if h.ndim != 3 or h.size(0) != 1:
                raise ValueError("Single view required")
            rows = h.size(1)
            stats["calls"][i] += 1
            entry = kwargs.get("cached_kv")
            if entry is not None:
                width = entry.key.size(-2)
                if rows != q or width not in (k, n) or width != entry.value.size(-2):
                    raise ValueError("Incorrect memory shape")
                stats["extra_keys"][i] += width - k
                stats["query"][i] += rows
                stats["query_pairs"][i] += width * rows
            else:
                if kwargs.get("train_size") != k or rows not in (k, k + q):
                    raise ValueError("Unexpected support execution")
                stats["support"][i] += k
                stats["pairs"][i] += k * k
                stats["query"][i] += rows - k
                stats["query_pairs"][i] += (rows - k) * k
        return hook

    with ExitStack() as stack:
        for i, block in enumerate(blocks):
            handle = block.register_forward_pre_hook(observe(i), with_kwargs=True)
            stack.callback(handle.remove)
        return fn(), stats


def _verify(record: dict, n: int, q: int, k: int) -> dict:
    """Require every block to consume exactly the promised number of keys."""
    if k == n:
        return anchor._verify(record, n, q, k) | {"projected": 0, "keys_ratio": 1.}
    tag, mode = METHODS[record["strategy"].split("_", 1)[1]]
    depth = len(record["calls"])
    layers = _layers(tag, depth)
    reads = [n - k if i in layers and mode != "split" else 0 for i in range(depth)]
    for key, expected in (
        ("calls", [1 + int(i in layers) for i in range(depth)]),
        ("support", [k] * depth), ("query", [q] * depth), ("summary", [0] * depth),
        ("pairs", [k * k] * depth), ("query_pairs", [(k + r) * q for r in reads]),
        ("extra_keys", reads),
    ):
        if depth < 1 or record[key] != expected:
            raise ValueError(f"Inconsistent execution trace at {key}")
    return dict(
        layers=depth, updates=k * depth, summaries=0, projected=sum(reads), keys_ratio=(k + sum(reads) / depth) / n,
        calls=sum(record["calls"]), query_updates=q * depth, calibration_updates=0,
        fraction=k / n, state_ratio=(k + q) / (n + q),
        total_pairs=(sum(record["pairs"]) + sum(record["query_pairs"])) / (depth * n * (n + q)),
        pair_ratio=(k / n)**2, query_ratio=sum(record["query_pairs"]) / (depth * n * q),
    )


# ---- No support calibration or auxiliary predictions
def _methods(
    view: anchor.View, ids: Tensor, ledger: anchor.DeepLedger, unused, args: argparse.Namespace, seed: int,
) -> Iterator[tuple]:
    for name in args.methods:
        tag, mode = METHODS[name]
        layers = _layers(tag, len(view.predictor.tf_icl.blocks))

        def run() -> Tensor:
            if name == "global":
                return view.deep(view.support[:, ids])
            with torch.autocast(view.x.device.type, enabled=view.precision != "fp32"):
                scores = projected_logits(
                    view.predictor, view.support, ids, view.queries, view.clf.n_classes_, layers, mode, args.ridge,
                )
                return scores / view.clf.softmax_temperature

        logits, stats = _measure(view.predictor, run, len(view.y), len(ids), view.queries.size(1))
        yield name, logits, stats, {}


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return anchor._outputs(args, batch, trials, _methods, lambda a, device: None)


def main() -> None:
    """Audit one deep support trajectory and read-only per-layer projections."""
    p = anchor.parser()
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--ridge", type=float, default=.01)
    args = p.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary, verify=_verify)
        return
    anchor.evaluate(args, tuple(args.methods), _outputs, (Path(__file__),))


if __name__ == "__main__":
    main()
