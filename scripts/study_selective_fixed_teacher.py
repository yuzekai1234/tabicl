"""Measure which use of the omitted rows matters when a full teacher has been enhanced.

    RUNNER=study_selective_fixed_teacher GPUS=2 bash scripts/study_selective.sh a246_bridge \
        --profiles 1/4 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
    python scripts/study_selective_fixed_teacher.py --name a246_bridge --summary st246_bridge

Only development tables. All K arms share the primary student support order
and label correction. The four-fit comparisons diagnose the cost of losing
deep keys, the representation map and column/row encoding separately. They
reuse intermediate results and cannot supply latency estimates.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import json
from pathlib import Path

import torch
from torch import Tensor

import _selective_dense_reader as enhanced
import study_selective_anchor as anchor
import study_selective_fair as fair
import study_selective_loo as study
from _selective_fixed_teacher import _restricted, _subset
from study_selective_bound import _bounded
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows
from tabicl.selective import AnchorClassifier


# ---- Budget ladder uses the same original labels, output blend and ordered K throughout
RULES = ("primary", "carry", "refit", "compact", "columns", "message", "late")
MODES = ("fullwrite", "fullall") + tuple(
    name + suffix for name in RULES for suffix in ("raw", "shift", "dual", "mean")
)


@torch.no_grad()
def _methods(
    args: argparse.Namespace, clf, x: Tensor, y: Tensor, seed: int, ids: Tensor, probes: Tensor,
    ledger: anchor.DeepLedger, teacher: Tensor, dense_cost: dict,
) -> Iterator[tuple]:
    n, q, c = len(y), len(x) - len(y), clf.n_classes_
    k, config, model = len(ids), clf.inference_config_, clf.model_.icl_predictor
    if len(probes) or k != (n + 3) // 4 or args.encoder != "first":
        raise ValueError("Only the declared quarter budget and precision are supported")
    query = x[n:]
    selected = torch.cat((x[ids], query))
    labels = y[ids]
    student = AnchorClassifier.from_budget(anchor.OFFICIAL, k, sample_seed=seed, device="cuda:0")
    student._fit_view(clf, "first", x[:n], y, AnchorPlan(ids, probes, None, "fixed", None))
    initial = student._message(selected, k)
    primary = initial.scores[k:]
    blocks = enhanced._build(clf, anchor.OFFICIAL, x, y, seed, student.repeats_ is not None)
    extra = enhanced._join(n, q, [(a.ids, a.extra) for a in blocks])[None]
    avg = torch.stack([a.message.scores[-q:] for a in blocks]).mean(0)

    def predict(h: Tensor, delta: Tensor | None, targets: Tensor) -> tuple[Tensor, dict]:
        def forward() -> Tensor:
            m = len(targets)
            with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
                keys = model.prepare_repr_cache(h[:, :m].clone(), targets[None])
                test = h[:, m:]
                if delta is not None:
                    keys = (keys.float() + delta[:, :m]).to(keys.dtype)
                    test = (test.float() + delta[:, m:]).to(test.dtype)
                return read_context(model, keys, test, c)[0].float() / clf.softmax_temperature

        return ledger.measure(forward)

    def report(tag: str, h: Tensor, delta: Tensor | None) -> Iterator[tuple]:
        logits, cost = predict(h, delta, labels)
        shifted = logits + student.shift_
        yield tag + "raw", logits, cost
        yield tag + "shift", shifted, cost
        yield tag + "dual", .75 * shifted + .25 * primary, cost
        yield tag + "mean", .75 * shifted + .25 * avg, cost

    def encode(rows: Tensor, targets: Tensor, channels: Tensor) -> Tensor:
        return tiled_rows(clf.model_, rows[None], targets[None], config, "first", extra_groups=channels)

    all_h = encode(x, y, extra)
    delta = enhanced._write(blocks, all_h, n)
    full, cost = predict(all_h, delta, y)
    yield "fullwrite", .75 * full + .25 * primary, cost
    yield "fullall", .75 * full + .25 * avg, cost
    h = _subset(all_h, n, ids)
    carry = _subset(delta, n, ids)
    refit = _restricted(blocks, n, ids, h)
    yield from report("carry", h, carry)
    yield from report("refit", h, refit)
    small = encode(selected, labels, _subset(extra, n, ids))
    restricted = _restricted(blocks, n, ids, small)
    yield from report("compact", small, restricted)
    yield from report("columns", small, initial(small))
    native = encode(selected, labels, student._extra(selected))
    yield from report("primary", native, initial(native))
    yield from report("message", native, _restricted(blocks, n, ids, native))
    yield from report("late", small, None)

    def distance(delta: Tensor, ref: Tensor) -> float:
        return float((delta.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-8))

    facts = dict(
        n=n, k=k, seed=seed, selected=anchor._signature(ids), q=q,
        k_projection=distance(refit[:, :k], carry[:, :k]), q_projection=distance(refit[:, k:], carry[:, k:]),
        k_encoding=distance(small[:, :k], h[:, :k]), q_encoding=distance(small[:, k:], h[:, k:]),
        k_encoded_write=distance(restricted[:, :k], refit[:, :k]),
        q_encoded_write=distance(restricted[:, k:], refit[:, k:]),
    )
    with (anchor.RESULTS / args.name / f"delta_{args.shard:02d}.jsonl").open("a") as fp:
        print(json.dumps(facts, allow_nan=False), file=fp)


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, study._choose, study._view)


def _verify(record: dict, n: int, q: int, k: int) -> dict:
    data = anchor._verify(record, n, q, k)
    arm = record["strategy"].removeprefix("sample_")
    complete = arm.startswith("full") or arm == "dense"
    if k != (n if complete else (n + 3) // 4) or record["probes"]:
        raise ValueError("Undeclared supports")
    enc = n if complete or arm.startswith(("carry", "refit")) else k
    return data | dict(encoded_keys=enc, encoded_rows=enc + q)


def main() -> None:
    """Require the same labels and quarter budget in the diagnostic."""
    parser = anchor.parser(("sample",))
    parser.set_defaults(profiles=["1/4"], selectors=["sample"], encoder="first")
    parser.add_argument("--limit", type=int, default=4096)
    args = parser.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary, _verify)
        return
    if args.profiles != ["1/4"] or args.encoder != "first":
        parser.error("Keep the quarter configuration")
    extra = ("_selective_fixed_teacher.py", "study_selective_loo.py", "_selective_dense_reader.py")
    files = (Path(__file__), Path(fair.__file__), *(Path(__file__).with_name(n) for n in extra))
    with _bounded():
        anchor.evaluate(args, MODES, _outputs, files)


if __name__ == "__main__":
    main()
