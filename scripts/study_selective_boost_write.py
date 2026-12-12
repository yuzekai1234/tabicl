"""Use the fixed a154 external tree in two roles without changing K.

    RUNNER=study_selective_boost_write GPUS=0 bash scripts/study_selective.sh a229_dev \
        --suites longdev --reader paired --profiles 1/4 --sample_seeds 17 71 209
    python scripts/study_selective_boost_write.py --name a229_dev --summary st229_dev

For the transfer study use --suites tabarena talent. Fit XGBoost on N to
predict Q only, or on U to predict both K and Q. The tree fitted on N can
never supply any representation written at K. Use the predeclared final
256-round readout in every comparison. This is an accuracy diagnostic.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch
from torch import Tensor
import xgboost as xgb

import study_selective_anchor as anchor
import study_selective_fair as fair
import study_selective_loo as study
import study_selective_native as native
import study_selective_tree_control as external
from profile_selective import _clock
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._anchor_posterior import RowMessage
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows
from tabicl.selective import AnchorClassifier


# ---- Fit supervision only to the support partition appropriate for each role
ARMS = ("shallow", "fullblend", "bareN", "lateN", "writeN", "lateU", "writeU", "switchU", "dual", "late")
PAIRS = {
    "dual": tuple(key for key in ARMS if key != "dual"),
    "writeU": ("lateU", "switchU"),
    "writeN": ("lateN", "fullblend"),
    "switchU": ("late",),
}


def _forests(
    x: Tensor, y: Tensor, ids: Tensor, c: int, seed: int,
) -> tuple[Tensor, Tensor, dict]:
    n, k = len(y), len(ids)
    if (not 1 < k < n or len(x) <= n or len(ids.unique()) != k or int(ids.min()) < 0 or int(ids.max()) >= n):
        raise ValueError("Expected a strict K subset of N and independent queries")
    kept = torch.ones(n, dtype=torch.bool, device=y.device)
    kept[ids] = False
    u = torch.where(kept)[0]
    test = x[n:]
    tic = _clock()
    all_query = external._boost(x[:n], y, test, c, seed)[256]
    toc = _clock()
    omitted = external._boost(x[u], y[u], torch.cat((x[ids], test)), c, seed)[256]
    end = _clock()
    if all_query.shape != (len(test), c) or omitted.shape != (k + len(test), c):
        raise ValueError("Mismatched external logits")
    diag = dict(n=n, k=k, q=len(test), c=c, seed=seed, version=xgb.__version__,
                n_ms=(toc - tic) * 1000, u_ms=(end - toc) * 1000)
    return all_query, omitted, diag


# ---- Keep K, column groups and projection settings fixed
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
        raise ValueError("Expected no probes and the standard column precision")
    full, u_scores, diag = _forests(x, y, ids, c, seed)
    diag.update(signature=anchor._signature(ids))
    with (native.RUNS / args.name / f"external_{args.shard:02d}.jsonl").open("a") as fp:
        print(json.dumps(diag), file=fp)
    yield "shallow", full, fair._cost(depth=len(dense_cost["calls"]))
    yield "fullblend", .75 * teacher + .25 * full, dense_cost

    plan = AnchorPlan(ids, probes, None, "fixed", None)
    student = AnchorClassifier.from_budget(anchor.OFFICIAL, k, sample_seed=seed, device="cuda:0")
    student._fit_view(clf, args.encoder, x[:n], y, plan)
    message = student._message(target, k)
    prior = message.scores[k:]

    def predict(h: Tensor, scores: Tensor | None = None) -> tuple[Tensor, dict]:
        delta = None
        if scores is not None:
            delta = RowMessage(scores, k, message.gain, fold_order=message.fold_order)(h)

        def forward() -> Tensor:
            with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
                support = model.prepare_repr_cache(h[:, :k].clone(), labels[None])
                test = h[:, k:]
                if delta is not None:
                    support = (support.float() + delta[:, :k]).to(support.dtype)
                    test = (test.float() + delta[:, k:]).to(test.dtype)
                return read_context(model, support, test, c)[0].float() / clf.softmax_temperature

        return ledger.measure(forward)

    def encode(groups: Tensor | None) -> Tensor:
        return tiled_rows(clf.model_, target[None], labels[None], config, args.encoder, extra_groups=groups)

    logits, cost = predict(encode(None))
    yield "bareN", student._correct(query, logits, full), cost
    h = encode(student._extra(target))
    logits, cost = predict(h)
    for tag, blend in (("late", prior), ("lateN", full), ("lateU", u_scores[k:])):
        yield tag, student._correct(query, logits, blend), cost
    logits, cost = predict(h, message.scores)
    yield "dual", student._correct(query, logits, prior), cost
    yield "writeN", student._correct(query, logits, full), cost
    logits, cost = predict(h, u_scores)
    yield "writeU", student._correct(query, logits, u_scores[k:]), cost
    yield "switchU", student._correct(query, logits, prior), cost


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, study._choose, study._view)


def main() -> None:
    """Validate all per-layer counts and export the predefined paired contrasts."""
    original = native._manifest

    def manifest(args: argparse.Namespace, jobs: list[dict]) -> dict:
        if (args.reader != "paired" or args.profiles != ["1/4"] or args.original_delta
                or args.memory != "wide" or args.sample_seeds != [17, 71, 209]):
            raise ValueError("Use the paired 1/4 reader with the first three seeds")
        meta = original(args, jobs)
        for file in (Path(__file__), Path(external.__file__)):
            meta["hashes"][str(file.resolve())] = hashlib.sha256(file.read_bytes()).hexdigest()
        meta["hashes"]["xgboost_version"] = xgb.__version__
        return meta

    with patch.object(native, "_manifest", manifest), patch.object(study, "_outputs", _outputs), patch.object(
        study, "MODES", ARMS,
    ), patch.object(native, "PAIR_CONTROLS", PAIRS):
        native.main()


if __name__ == "__main__":
    main()
