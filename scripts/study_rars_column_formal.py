"""Recompute official feature controls after the global validation coefficients are fixed.

    bash scripts/run_rars_unified.sh cgf1 4 4 1 study_rars_column_formal.py --validation uj_grid

Every trial saves the pre-fusion terms, including both native digits where
required. Scoring begins only after all predictions for the split are sealed.
Keep all intermediate arrays on A800. Use report_rars_column_formal.py for
table averages, calibration sensitivity and independent endpoint checks.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from functools import partial
import json
import os
from pathlib import Path
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch
import warnings

import numpy as np
import torch
from torch import Tensor

import _rars_compact_score as core
import _rars_rei_recipe as recipe
from _rars_append_inputs import features
from _rars_column_mix import GRID, INPUTS, METHODS, scores
from _rars_reg_data import file_hash
from _rars_reg_run import _claim, fingerprint as code_hash
from _rars_value_fixed import fixed_codes, marginal
from _rars_value_write import encoded, prior
from audit_rars_append import _Augmented
from compare_selective_paper import SEEDS, _bounded, bench
from study_rars_compact import _costs, read_forest
from study_rars_reg_bank import ROOT
from study_rars_union import ROOT as PRIMARY, _read
from study_rars_union_access import TAGS
from study_rars_union_inputs import FILES as PARENT_FILES, OUT as PARENT
from study_rars_value import BASE, fingerprint, load_split, manifest, phase


# ---- Reject any coefficient file other than a complete training-only selection
OUT = BASE / "column_grid"
FILES = PARENT_FILES + (
    "study_rars_column_formal.py", "_rars_column_mix.py", "_rars_latin.py", "report_rars_column_grid.py",
)
MATCH = {
    "native_plain": ("prior", "late"), "native_injected": ("write", "proposed"),
    **{key+"_plain": (key+"_only", key) for key in INPUTS[1:]},
}


def validation(name: str) -> tuple[dict[str, int], str]:
    """Verify all training-only files, not only the eight coefficients."""
    if not name.isidentifier():
        raise ValueError("Invalid reference")
    path = ROOT / name / "weights.json"
    config = json.loads(path.read_text())
    if (config["suite"] != "talent" or config["tables"] != 200 or config["step"] != 5
            or config["primary"] != "mean_training_validation_logloss" or config["trials"] != list(SEEDS)
            or config["folds"] != [541, 1699, 4111]
            or set(config["weights"]) != set(METHODS) or not set(config["weights"].values()) <= set(GRID)
            or set(config["files"]) != {"tables.csv", "choices.csv", "draws.csv", "grid.csv"}
            or any(file_hash(path.parent / f) != sha for f, sha in config["files"].items())):
        raise ValueError("Unexpected validation archive")
    return config["weights"], file_hash(path)


# ---- Generate logits without using any outcomes or per-table calibration choices
def _trial(meta: dict, original: dict, views: list, y: Tensor, position: int, trial: int, bank: dict) -> dict:
    info, heads, target, order, score = _read(position, trial, meta, views, y, bank)
    k, c = len(target), score.logits.size(1)
    direct = score.logits[k:]
    signal = recipe.categorical(y, target, score, order)
    p = (score.logits-prior(y, target, c)).softmax(1)
    field = fingerprint(score.logits, score.parts)
    if (any(info[key] != original[key] for key in TAGS) or original["weight"] != recipe.CLASS_WEIGHT
            or k != (len(y)+3)//4 or field != original["field"] or fingerprint(direct) != original["output"]):
        raise ValueError("Changed input, code or evidence")
    src = features(signal, p, group=heads[0].table.spec.group_size)
    values = {name: [] for name in METHODS}
    neural = {name: 0 for name in INPUTS}
    work = {name: {} for name in INPUTS}
    trace = []
    maps = []
    for j, h in enumerate(heads):
        maps.append(h.mapping.cpu())
        offset = prior(h.mapping[y], h.mapping[target], h.table.c)
        for key in INPUTS:
            ctx = h.ctx if key == "native" else _Augmented(h, src[key])
            if ctx.k != k or ctx.key != h.ctx.key:
                raise ValueError("Support changed")
            before = fingerprint(ctx.hidden, ctx.active, h.mapping, offset, signal.scores, order)
            raw = h.raw if key == "native" else ctx.evaluate().logits
            with phase(work[key], f"head{j}"):
                change = recipe.update(ctx.hidden[0], signal)
            out = ctx.evaluate(change[None])
            if before != fingerprint(ctx.hidden, ctx.active, h.mapping, offset, signal.scores, order):
                raise ValueError("Modified shared state")
            if out.cost != ctx.cost or out.key != h.ctx.key or out.k != k:
                raise ValueError("Changed neural cost or identity")
            neural[key] += sum(out.cost.values())
            values[key+"_plain"].append((raw+offset).cpu())
            values[key+"_injected"].append((out.logits+offset).cpu())
            trace.append((key, j, before, fingerprint(change)))
            del ctx, raw, out, change
    if (neural["native"] != original["neural"]
            or any(neural[key] != original["neural_inputs"][key] for key in INPUTS[1:])
            or fingerprint(score.logits, score.parts) != field):
        raise ValueError("Feature bill or reader drift")
    writes = {name: sum(x.get("matmul", 0) for x in rows.values()) for name, rows in work.items()}
    if len(set(writes.values())) != 1 or writes["native"] <= 0:
        raise ValueError("Same-width correction should incur the same matrix work")
    terms = {key: fingerprint(*v) for key, v in values.items()}
    return dict(maps=maps, terms=values, direct=direct.cpu().clone(), receipt=dict(
        **{k: info[k] for k in TAGS}, trace=trace, terms=terms, field=field, output=original["output"],
        neural_inputs=neural, writes=writes,
    ))


class _Head:
    """Saved class coordinates, with no model reference or labels."""

    def __init__(self, mapping: Tensor, width: int):
        self.mapping = mapping
        self.table = SimpleNamespace(c=width)

    def project(self, p: Tensor) -> Tensor:
        """Match the exact ordered probability reduction of the original decoder."""
        return marginal(self, p)


def _score(row: dict, anchor: dict, classes: np.ndarray, truth: np.ndarray) -> dict:
    record, terms = row["receipt"], row["terms"]
    direct = row["direct"].cuda()
    mappings = row["maps"]
    heads = [_Head(m.cuda(), v.size(1)) for m, v in zip(mappings, terms["native_plain"], strict=True)]
    if (fingerprint(*mappings) != anchor["code"] or fingerprint(direct) != anchor["output"]
            or set(terms) != set(METHODS) or any(record[k] != anchor[k] for k in TAGS)):
        raise ValueError("Decoder metadata disagreement")
    metrics, hashes = {}, {}
    for name, value in terms.items():
        if fingerprint(*value) != record["terms"][name]:
            raise ValueError("Damaged logits")
        metrics[name], hashes[name] = {}, {}
        for w, x in scores(heads, [v.cuda() for v in value], direct):
            sha = fingerprint(x)
            if w == 100 and sha != anchor["output"]:
                raise ValueError("Direct readout changed")
            if name in MATCH and w in (0, 60):
                ref = MATCH[name][int(w == 60)]
                if sha != anchor["hashes"][ref]:
                    raise ValueError(("Changed reference logits", name, w))
            if not torch.isfinite(x).all():
                raise ValueError("Non-finite output")
            prob = x.softmax(1).cpu().numpy()
            result = bench.metrics(truth, classes, prob, classes)
            if name in MATCH and w in (0, 60) and result != anchor["metrics"][ref]:
                raise ValueError(("Disagreement with the prior metric", name, w))
            metrics[name][str(w)] = {key: float(v) for key, v in result.items()}
            hashes[name][str(w)] = sha
    return dict(**record, hashes=hashes, metrics=metrics)


def evaluate(idx: int, task: tuple, wide: bool, identity: str, weights: str) -> dict:
    """Score a sealed set of predictions. A previous unscored cache may be resumed."""
    parent = PARENT / f"{idx}.json"
    previous = json.loads(parent.read_text())
    meta, old, y, classes, truth = load_split(idx, *task)
    if (meta != previous["meta"] or previous["code_sha"] != code_hash(PARENT_FILES)
            or previous["main_sha"] != file_hash(PRIMARY / parent.name)):
        raise ValueError("Primary archive mismatch")
    identity_fields = dict(meta=meta, parent_sha=file_hash(parent), weights_sha=weights, code_sha=identity)
    dest = OUT / f"{idx}.pt"
    if not dest.exists():
        bank = read_forest(meta, wide)
        views = encoded(old, y, len(classes))
        with fixed_codes(core) if meta["c"] > 10 else nullcontext():
            rows = [_trial(meta, original, views, y, i, trial, bank)
                    for i, (trial, original) in enumerate(zip(SEEDS, previous["rows"], strict=True))]
        tmp = dest.with_suffix(f".{os.getpid()}.partial")
        torch.save(dict(**identity_fields, rows=rows), tmp)
        os.link(tmp, dest)
        tmp.unlink()
        del bank, rows, views
    data = torch.load(dest, map_location="cpu", weights_only=True)
    if any(data[k] != val for k, val in identity_fields.items()):
        raise ValueError("Sealed input mismatch")
    rows = [_score(row, anchor, classes, truth) for row, anchor in zip(data["rows"], previous["rows"], strict=True)]
    return dict(**identity_fields, prediction_sha=file_hash(dest), rows=rows)


# ---- Multiple independent workers can resume individual missing splits
@torch.no_grad()
def main() -> None:
    """Take unfinished official trials in descending order of estimated cost."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indices", type=int, nargs="+")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--validation", required=True)
    args = parser.parse_args()
    choices, weight_hash = validation(args.validation)
    print("training coefficients and archive", choices, weight_hash, flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    warnings.filterwarnings("once")
    torch.set_num_threads(2)
    jobs, done, errors = manifest(), 0, 0
    shape = _costs(len(jobs))
    identity = code_hash(FILES)
    queue = sorted(args.indices or shape, key=lambda i: shape[i][0], reverse=not args.reverse)
    with _bounded(), patch.object(core, "metric", partial(core.metric, ordered=True)):
        for idx in queue:
            path = OUT / f"{idx}.json"
            if path.exists():
                continue
            with _claim(path.with_suffix(".lock")) as owned:
                if path.exists() or not owned:
                    continue
                start = time.monotonic()
                print("begin", idx, jobs[idx][0]["dataset"], flush=True)
                try:
                    record = evaluate(idx, jobs[idx], shape[idx][1], identity, weight_hash)
                    tmp = path.with_suffix(f".{os.getpid()}.tmp")
                    tmp.write_text(json.dumps(record, allow_nan=False))
                    os.link(tmp, path)
                    tmp.unlink()
                    print("done", idx, round(time.monotonic()-start, 3), flush=True)
                    done += 1
                except Exception:
                    errors += 1
                    traceback.print_exc()
                    if errors >= 2:
                        raise
                torch.cuda.empty_cache()
    print("verified", done, "errors", errors)
    if errors:
        raise RuntimeError("Unverified comparisons")


if __name__ == "__main__":
    main()
