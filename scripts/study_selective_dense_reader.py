"""Give full-context TabICLv2 the same form of input enhancement as the K-row model.

    RUNNER=study_selective_dense_reader GPUS=2 bash scripts/study_selective.sh a239_dev \
        --suites longdev --reader paired --profiles 1/4 --sample_seeds 17 71 209
    python scripts/study_selective_dense_reader.py --name a239_dev --summary st239_dev

This is an additional accuracy control. It makes four shallow fits for
the full teacher, never splitting the N deep keys. The student's single
K and teacher's N are both measured with actual hooks. The two models
share a primary shallow output term, with a four-fit alternative for N.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import hashlib
import json
import math
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch
from torch import Tensor

import _selective_dense_reader as enhanced
import study_selective_anchor as anchor
import study_selective_fair as fair
import study_selective_loo as study
import study_selective_native as native
from study_selective_bound import _bounded
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows
from tabicl.selective import AnchorClassifier


ARMS = ("dual", "fullblend", "fullmean", "fullcolumns", "fullwrite", "fullall", "fullplain", "fullraw")
PAIRS = {
    "dual": ARMS[1:],
    "fullwrite": ("fullblend", "fullcolumns", "fullplain"),
    "fullall": ("fullmean", "fullwrite"),
    "fullplain": ("fullblend",),
}


# ---- Fix the student's K. Build the teacher's partitions by size and seed alone.
@torch.no_grad()
def _methods(
    args: argparse.Namespace, clf, x: Tensor, y: Tensor, seed: int, ids: Tensor, probes: Tensor,
    ledger: anchor.DeepLedger, teacher: Tensor, dense_cost: dict,
) -> Iterator[tuple]:
    n, q, c = len(y), len(x) - len(y), clf.n_classes_
    k, config, model = len(ids), clf.inference_config_, clf.model_.icl_predictor
    if len(probes) or k != (n + 3) // 4 or args.encoder != "first":
        raise ValueError("Only the unchanged quarter configuration is supported")
    query = x[n:]
    student = AnchorClassifier.from_budget(anchor.OFFICIAL, k, sample_seed=seed, device="cuda:0")
    student._fit_view(clf, args.encoder, x[:n], y, AnchorPlan(ids, probes, None, "fixed", None))
    (d, s), cost = ledger.measure(lambda: student._forward(query))
    yield "dual", student._correct(query, d, s), cost
    yield "fullblend", .75 * teacher + .25 * s, dense_cost
    repeats = student.repeats_ is not None
    del student
    blocks = enhanced._build(clf, anchor.OFFICIAL, x, y, seed, repeats)
    extra = enhanced._join(n, q, [(a.ids, a.extra) for a in blocks])
    avg = torch.stack([a.message.scores[-q:] for a in blocks]).mean(0)
    details = dict(
        seed=seed, n=n, q=q, k=k, selected=anchor._signature(ids), repeats=repeats,
        parts=[anchor._signature(a.ids) for a in blocks], counts=[len(a.ids) for a in blocks],
        rows=sum(len(a.ids) + q for a in blocks), geometry=sum(n - len(a.ids) for a in blocks),
    )
    with (native.RUNS / args.name / f"partition_{args.shard:02d}.jsonl").open("a") as fp:
        print(json.dumps(details), file=fp)
    yield "fullmean", .75 * teacher + .25 * avg, dense_cost

    def predict(h: Tensor, delta: Tensor | None = None) -> tuple[Tensor, dict]:
        def forward() -> Tensor:
            with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
                keys = model.prepare_repr_cache(h[:, :n].clone(), y[None])
                queries = h[:, n:]
                if delta is not None:
                    keys = (keys.float() + delta[:, :n]).to(keys.dtype)
                    queries = (queries.float() + delta[:, n:]).to(queries.dtype)
                return read_context(model, keys, queries, c)[0].float() / clf.softmax_temperature

        return ledger.measure(forward)

    h = tiled_rows(clf.model_, x[None], y[None], config, args.encoder)
    plain, cost = predict(h, enhanced._write(blocks, h, n))
    yield "fullplain", .75 * plain + .25 * s, cost
    del h
    h = tiled_rows(clf.model_, x[None], y[None], config, args.encoder, extra_groups=extra[None])
    columns, cost = predict(h)
    yield "fullcolumns", .75 * columns + .25 * s, cost
    output, cost = predict(h, enhanced._write(blocks, h, n))
    yield "fullraw", output, cost
    yield "fullwrite", .75 * output + .25 * s, cost
    yield "fullall", .75 * output + .25 * avg, cost


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, study._choose, study._view)


# ---- Explicit N accounting for every augmented teacher, including output-only variants.
def _traces(raw: pd.DataFrame, traces: list[dict]) -> pd.DataFrame:
    if len(traces) != len(raw):
        raise ValueError("Trace count changed")
    records = []
    for row, entry in zip(raw.itertuples(), traces):
        if any(str(getattr(row, k)) != str(entry[k]) for k in anchor.IDENTITY):
            raise ValueError("Observation and trace identities differ")
        tag = row.strategy.removeprefix("sample_")
        expected_role = "dense" if tag == "dense" else "anchor" if tag == "dual" else "full"
        selected = row.n if tag == "dense" else math.ceil(row.n / 4)
        expected = selected if tag == "dual" else row.n
        if (tag not in (*ARMS, "dense") or row.k != expected or entry.get("selection", row.n) != selected
                or entry["probes"] or entry["role"] != expected_role or len(entry["calls"]) != 12):
            raise ValueError("Unexpected reader or teacher cost")
        cost = anchor._verify(entry, row.n, row.q, expected)
        records.append(dict(**cost, active_sha=entry["indices"], selected=selected))
    return pd.concat((raw.reset_index(drop=True), pd.DataFrame(records)), axis=1)


def main() -> None:
    """Run matched full-teacher controls or summarize them."""
    original = native._manifest

    def manifest(args: argparse.Namespace, jobs: list[dict]) -> dict:
        if (args.reader != "paired" or args.profiles != ["1/4"] or args.original_delta
                or args.memory != "wide" or args.sample_seeds != [17, 71, 209]):
            raise ValueError("Use 1/4 paired and the first three seeds")
        meta = original(args, jobs)
        for path in (Path(__file__), Path(enhanced.__file__)):
            meta["hashes"][str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
        return meta

    with _bounded(), patch.object(native, "_manifest", manifest), patch.object(native, "_traces", _traces), patch.object(
        study, "_outputs", _outputs,
    ), patch.object(study, "MODES", ARMS), patch.object(native, "PAIR_CONTROLS", PAIRS):
        native.main()


if __name__ == "__main__":
    main()
