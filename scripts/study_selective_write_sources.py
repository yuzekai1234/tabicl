"""Change the evidence written into ICL while keeping every other input fixed.

    RUNNER=study_selective_write_sources GPUS=0 bash scripts/study_selective.sh a228_dev \
        --suites longdev --reader paired --profiles 1/4 --sample_seeds 17 71 209
    python scripts/study_selective_write_sources.py --name a228_dev --summary st228_dev

Use --suites tabarena talent on the predeclared transfer splits. All variants
share the selected row IDs, input groups, labels, deep class correction and
output logits from the original shallow predictor. Diagnostics reuse common
work. Timings belong to the independent estimator grid, not this script.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
import hashlib
from pathlib import Path
from unittest.mock import patch

import torch
from torch import Tensor

import study_selective_anchor as anchor
import study_selective_fair as fair
import study_selective_loo as study
import study_selective_native as native
from tabicl._model._anchor_fold import FoldBank, FoldGeometry, FoldPrior, FoldReadout
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._anchor_posterior import RowMessage
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows
from tabicl.selective import AnchorClassifier


# ---- Channel ablations on the same address book
# Four pooled neighbors, four order windows, two tied counts, three boosting checkpoints.
RETAIN = {
    "complete": tuple(range(13)),
    "lookup": tuple(range(10)),
    "trees": (10, 11, 12),
    "pool": (0, 1, 2, 3),
    "nopool": tuple(range(4, 13)),
    "noorder": (0, 1, 2, 3, 8, 9, 10, 11, 12),
    "noties": (0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12),
}
CONTROLS = ("late", "permuted", "one", "two", *tuple(key for key in RETAIN if key != "complete"))


@contextmanager
def _capture() -> Iterator[list[FoldBank]]:
    """Hold onto the fitted bank only within this isolated study process."""
    original = FoldBank.build
    saved = []

    def build(geometry: FoldGeometry, x: Tensor, y: Tensor, limit: int = 96) -> FoldBank:
        bank = original(geometry, x, y, limit)
        saved.append(bank)
        return bank

    with patch.object(FoldBank, "build", staticmethod(build)):
        yield saved
    if len(saved) != 1:
        raise RuntimeError("Expected exactly one bank per estimator")


@torch.no_grad()
def _recalibrate(bank: FoldBank, order: Tensor, query: Tensor) -> dict[str, Tensor]:
    """Fit each reduced readout with its own parameters on the identical two K folds."""
    k = len(bank.x)
    g = bank.geometry.calibration
    c = g.memory.classes
    count = torch.bincount(g.y.long(), minlength=c)
    projected = {key: bank.x.new_empty(k + len(query), c, dtype=torch.float32) for key in RETAIN}
    if (order.shape != (k,) or not torch.equal(order.sort().values, torch.arange(k, device=order.device))
            or bank.tree.shape != (k, c, 3)):
        raise ValueError("Need a complete partition and the three cumulative tree scores")
    first, second = order.tensor_split(2)
    for source, held in ((first, second), (second, first)):
        channels = bank.training(held)
        if channels.shape != (k, c, 13):
            raise ValueError("Unexpected channel order or count")
        for tag, ids in RETAIN.items():
            reduced = channels if tag == "complete" else channels[:, :, list(ids)].contiguous()
            readout = FoldReadout.fit(reduced[source], bank.y[source], count, k)
            projected[tag][held] = readout.apply(reduced[held])
    train, test = bank.training(order[:0]), bank.predict(query)
    for tag, ids in RETAIN.items():
        a = train if tag == "complete" else train[:, :, list(ids)].contiguous()
        b = test if tag == "complete" else test[:, :, list(ids)].contiguous()
        projected[tag][k:] = FoldReadout.fit(a, bank.y, count, k).apply(b)
    return projected


# ---- Change U only for the writing path
def _sources(n: int, k: int, seed: int, device: torch.device) -> Iterator[tuple[str, Tensor, Tensor]]:
    """Nested uniform K and 2K subsets of U, then all U with its labels permuted."""
    if k < 2 or n < 2 * k:
        raise ValueError("Need at least 2K omitted rows")
    rng = torch.Generator(device=device).manual_seed(seed + 1927)
    order = torch.randperm(n, generator=rng, device=device)
    for name, size in (("one", k), ("two", 2 * k)):
        rows = order[:size].sort().values
        yield name, rows, rows
    yield "permuted", torch.arange(n, device=device), torch.randperm(n, generator=rng, device=device)


def _methods(
    args: argparse.Namespace, clf, x: Tensor, y: Tensor, seed: int, ids: Tensor, probes: Tensor,
    ledger: anchor.DeepLedger, teacher: Tensor, dense_cost: dict,
) -> Iterator[tuple]:
    n, k, c = len(y), len(ids), clf.n_classes_
    query = x[n:]
    target = torch.cat((x[ids], query))
    labels = y[ids]
    config = clf.inference_config_
    model = clf.model_.icl_predictor
    if len(probes) or args.encoder != "first":
        raise ValueError("Require the native single view without extra slots")

    plan = AnchorPlan(ids, probes, None, "fixed", None)
    student = AnchorClassifier.from_budget(anchor.OFFICIAL, k, sample_seed=seed, device="cuda:0")
    with _capture() as banks:
        student._fit_view(clf, args.encoder, x[:n], y, plan)
    h = tiled_rows(clf.model_, target[None], labels[None], config, args.encoder, extra_groups=student._extra(target))
    message = student._message(target, k)
    prior = message.scores[k:].clone()

    def predict(scores: Tensor | None) -> tuple:
        delta = None
        if scores is not None:
            delta = RowMessage(scores, k, message.gain, fold_order=message.fold_order)(h)

        def forward() -> Tensor:
            with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
                active = model.prepare_repr_cache(h[:, :k].clone(), labels[None])
                test = h[:, k:]
                if delta is not None:
                    active = (active.float() + delta[:, :k]).to(active.dtype)
                    test = (test.float() + delta[:, k:]).to(test.dtype)
                return read_context(model, active, test, c)[0].float() / clf.softmax_temperature

        result, cost = ledger.measure(forward)
        return student._correct(query, result, prior), cost

    yield "dual", *predict(message.scores)
    yield "late", *predict(None)
    variants = _recalibrate(banks.pop(), message.fold_order, query)
    torch.testing.assert_close(variants.pop("complete"), message.scores, rtol=1e-5, atol=1e-5)
    for key, scores in variants.items():
        yield key, *predict(scores)
    del variants, scores
    u = student.groups_
    for tag, features, truth in _sources(len(u.x), k, seed, y.device):
        other = FoldPrior.fit(u.x[features], u.y[truth], c, seed, "wide", 16, (x[ids], labels))
        if not torch.equal(other.order, message.fold_order):
            raise ValueError("Calibration assignment changed")
        yield tag, *predict(other.read(target, k))
        del other
    if not torch.equal(prior, message.scores[k:]):
        raise RuntimeError("The final shallow scores changed")


# ---- Share the frozen split reader, paired metrics and per-layer checks
def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, study._choose, study._view)


def main() -> None:
    """Run only the predeclared paired quarter-budget experiment."""
    original = native._manifest

    def manifest(args: argparse.Namespace, jobs: list[dict]) -> dict:
        if (args.reader != "paired" or args.profiles != ["1/4"] or args.original_delta
                or args.memory != "wide" or args.sample_seeds != [17, 71, 209]):
            raise ValueError("Use the paired 1/4 reader with the first three seeds")
        meta = original(args, jobs)
        meta["hashes"][str(Path(__file__).resolve())] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        return meta

    with patch.object(native, "_manifest", manifest), patch.object(study, "_outputs", _outputs), patch.object(
        study, "MODES", ("dual", *CONTROLS),
    ), patch.object(native, "PAIR_CONTROLS", {"dual": CONTROLS, "two": ("one",), "lookup": ("trees", "late")}):
        native.main()


if __name__ == "__main__":
    main()
