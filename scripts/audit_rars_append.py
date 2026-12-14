"""Same-evidence feature concatenation and row-geometry interventions on A800.

    python scripts/audit_rars_append.py add00 0
    python scripts/audit_rars_append.py smoke00 0 --indices 2 10 237

See docs/rars_value_appendix_protocol.md. Reuse only the training-only
evidence that created the strong direct-fusion and pre-ICL treatments.
Evaluate all candidate logits before looking at any held-out scores.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import time
import traceback
from typing import Iterator
import warnings

import torch
from torch import Tensor

import _rars_value_write as writer
from _rars_value_fixed import fixed_codes, marginal
from _rars_value_predict import _validate, collapse
from _rars_value_write import Head, controls, decode, encoded, open_heads, prior
from _selective_flop_context import Context
from _selective_neural_flops import ShapeTrace
from audit_rars_interventions import _field
from compare_selective_paper import _bounded, bench
from study_rars_value import BASE, fingerprint, load_split, manifest, restricted
from tabicl._model._tiled_context import tiled_rows

FOLDER = BASE / "append"
INPUT = ("zeros", "posterior", "logratio", "empty", "triple", "all_fields")
HIDDEN = ("joint_perm", "split_perm", "row_sign", "support_sign")
REFS = ("late", "proposed", "write", "rotation")


# ---- Preserve the unmodified epoch, ordered context and cost trace
class _Augmented(Context):
    def __init__(self, head: Head, extra: Tensor) -> None:
        """Repeat only the chosen native path, including all extra column/row work."""
        ctx = head.ctx
        table = head.table
        model, config = table.model, table.config
        self.table, self.k, self.key = table, ctx.k, ctx.key
        self.labels, self.target = ctx.labels, ctx.target
        grouped = extra.ndim == 3
        if len(extra) != len(ctx.target) or not torch.isfinite(extra).all():
            raise ValueError("Wrong evidence rows")
        if not grouped:
            self.target = torch.cat((self.target, extra.to(self.target.dtype)), dim=1)
        self.cost = table.spec.count(self.k, len(table.query), self.target.size(1), extra.size(1) if grouped else 0)
        with ShapeTrace(model).capture() as prefix:
            self.hidden = tiled_rows(model, self.target[None], self.labels, config, "first",
                                     extra_groups=extra[None] if grouped else None)
            with torch.autocast(table.x.device.type, enabled=config.ICL_CONFIG.use_amp):
                self.active = model.icl_predictor.prepare_repr_cache(self.hidden[:, :self.k].clone(), self.labels)
        self.linear, self.shapes = prefix.actual, prefix.shapes


def _standardize(x: Tensor, order: Tensor) -> Tensor:
    k = len(order)
    out = torch.empty_like(x)
    for sample, target in [(fold, fold) for fold in order.tensor_split(2)] + [(order, slice(k, None))]:
        scale, shift = torch.std_mean(x[sample], dim=0, unbiased=False)
        out[target] = ((x[target]-shift)/scale.clamp_min(.01)).clamp(-5., 5.)
    return out


def features(h: Head, prob: Tensor, parts: Tensor, order: Tensor) -> dict[str, Tensor]:
    """Use no test-batch moments. Keep all independent class contrasts in the wide variant."""
    g = h.project(prob)
    labels = h.mapping
    local = prob / g[:, labels].clamp_min(1.e-9)
    values = marginal(h, parts * local[..., None])
    if g.shape[1] < 2 or h.table.spec.group_size != 3:
        raise ValueError("Requires the official three-coordinate configuration")
    disp = values[:, :-1] - values[:, -1:]
    post = g[:, :-1]
    log = g.clamp_min(1.e-6).log()
    odds = log[:, :-1] - log[:, -1:]
    bundle = torch.cat((post[..., None], odds[..., None], disp), 2)
    padding = (-bundle.size(2)) % 3
    if padding:
        bundle = torch.nn.functional.pad(bundle, (0, padding))
    triple = torch.stack((post, odds, disp.std(2, unbiased=False)), 2)
    return dict(zeros=torch.zeros_like(post), posterior=_standardize(post, order),
                logratio=_standardize(odds, order), empty=torch.zeros_like(triple),
                triple=_standardize(triple, order), all_fields=_standardize(bundle, order).reshape(len(prob), -1, 3))


def geometry(first: Tensor, last: Tensor, order: Tensor, seed: int) -> Iterator[tuple[str, Tensor]]:
    """Preserve all message norms. Cross-side dot products survive a joint permutation."""
    v = first + last
    k = len(order)
    shared = controls(first, last, order)["rotation"]
    yield "proposed", v
    yield "joint_perm", shared
    gen = torch.Generator(device=v.device).manual_seed(seed+1439)
    other = torch.randperm(v.size(1), generator=gen, device=v.device)
    yield "split_perm", torch.cat((shared[:k], shared[k:, other]))
    signs = torch.randint(0, 2, v.shape, device=v.device, generator=gen, dtype=torch.int8)
    yield "row_sign", v * (2*signs-1)
    yield "support_sign", torch.cat((-v[:k], v[k:]))


def _predict(views: list, labels: Tensor, data: dict, orig: dict, meta: dict) -> tuple[dict, dict]:
    ids, order = _validate(data, labels, meta)
    heads = open_heads(views, ids)
    check = dict(raw_hash=fingerprint(collapse(heads)), assigned=fingerprint(ids),
                 folds=fingerprint(order), code=fingerprint(*(h.mapping for h in heads)), k=len(ids),
                 seed=data["seed"], trial=data["trial"], neural=sum(sum(h.ctx.cost.values()) for h in heads))
    if any(orig[key] != value for key, value in check.items()):
        raise RuntimeError("Different native control")
    ref = orig["both"]
    target = labels[ids]
    p, m, out = _field(data["both"], ref, labels, target)
    values, costs, shifts = {}, {}, []
    for h in heads:
        offset = prior(h.mapping[labels], h.mapping[target], h.table.c)
        shifts.append(offset)
        values.setdefault("late", []).append(h.raw + offset)
        sources = features(h, p, m, order)
        if tuple(sources) != INPUT:
            raise RuntimeError("Incomplete appended controls")
        for tag, extra in sources.items():
            alt = _Augmented(h, extra).evaluate()
            if alt.k != len(ids) or alt.key != h.ctx.key:
                raise ValueError("Augmented pass changed support")
            costs[tag] = costs.get(tag, 0) + sum(alt.cost.values())
            values.setdefault(tag, []).append(alt.logits + offset)
        first, last = writer.components(h, target, p, m, order)
        for tag, msg in geometry(first, last, order, orig["seed"]):
            native = h.ctx.evaluate(.25 * msg[None])
            if native.cost != h.ctx.cost or native.key != h.ctx.key or native.k != h.ctx.k:
                raise ValueError("Geometry control changed native trace")
            values.setdefault(tag, []).append(native.logits + offset)
    if fingerprint(*shifts) != ref["prior"] or costs["zeros"] != costs["posterior"] or costs["empty"] != costs["triple"]:
        raise ValueError("Changed prior or intervention size")
    scores = {tag: decode(heads, native, out, .60) for tag, native in values.items()}
    scores["write"] = collapse(heads, values["proposed"])
    for name in INPUT:
        scores[name+"_only"] = collapse(heads, values[name])
    check.update(evidence=ref["evidence"], output=ref["output"], weight=ref["weight"],
                 prior=ref["prior"], costs=costs)
    return scores, check

# ---- No label access before the complete paired output
def evaluate(idx: int, task: dict, j: int) -> dict:
    """Recreate fixed-order results and record native shape bills for all added features."""
    meta, old, labels, classes, truth = load_split(idx, task, j)
    views = encoded(old, labels, len(classes))
    orig = json.loads((BASE / "predict" / f"{idx}.json").read_text())
    data = torch.load(BASE / "main" / f"{idx}.pt", weights_only=True, map_location="cpu")
    if orig["meta"] != meta or data["meta"] != meta:
        raise ValueError("Changed split")
    fixed = len(classes) > 10
    reference = json.loads((BASE / "fixed" / "main" / f"{idx}.json").read_text()) if fixed else orig
    rows = []
    with fixed_codes() if fixed else nullcontext():
        for case, source, control in zip(data["rows"], orig["rows"], reference["rows"], strict=True):
            with restricted(meta["n"] * meta["c"] >= 1_000_000):
                scores, record = _predict(views, labels, case, source, meta)
            expected = control["official"] if fixed else control["metrics"]
            if record["assigned"] != control["assigned"] or record["trial"] != control["trial"]:
                raise ValueError("Different fixed-order support")
            metrics = {}
            for group, value in scores.items():
                if not torch.isfinite(value).all():
                    raise ValueError("Nonfinite logits")
                result = bench.metrics(truth, classes, value.softmax(1).cpu().numpy(), classes)
                metrics[group] = {k: float(v) for k, v in result.items()}
            for key in REFS:
                name = "joint_perm" if key == "rotation" else key
                if metrics[name] != expected[key]:
                    raise ValueError(("Changed matched comparator", idx, record["trial"], key))
            rows.append(dict(**record, metrics=metrics))
            del scores
    return dict(meta=meta, rows=rows)


def _jobs(args: argparse.Namespace) -> Iterator[tuple[int, Path]]:
    folder = FOLDER / ("tickets" if args.indices is None else "retry_" + args.run)
    folder.mkdir(parents=True, exist_ok=True)
    if args.indices is not None:
        queue = args.indices
    else:
        costs = {}
        for i in range(1340):
            item = json.loads((BASE / "original" / f"{i}.json").read_text())
            costs[i] = item["full_cost"]
        queue = sorted(costs, key=lambda i: -costs[i])
    for i in queue:
        file = FOLDER / f"{i}.json"
        ticket = folder / str(i)
        if file.exists() or ticket.exists():
            continue
        try:
            with ticket.open("x") as fp:
                fp.write(f"{args.run} {args.worker}\n")
        except FileExistsError:
            continue
        yield i, file


@torch.no_grad()
def main() -> None:
    """Use atomic assignment and separate run logs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("worker", type=int)
    parser.add_argument("--indices", nargs="+", type=int)
    args = parser.parse_args()
    warnings.filterwarnings("once")
    torch.set_num_threads(2)
    jobs, errors = manifest(), 0
    with _bounded():
        for i, file in _jobs(args):
            start = time.time()
            print("begin", i, jobs[i][0]["dataset"], start, flush=True)
            try:
                result = evaluate(i, *jobs[i])
                temp = file.with_suffix(f".{os.getpid()}.partial")
                temp.write_text(json.dumps(result, allow_nan=False))
                os.link(temp, file)
                temp.unlink()
                print("done", i, round(time.time()-start, 3), flush=True)
            except Exception:
                traceback.print_exc()
                errors += 1
            torch.cuda.empty_cache()
    if errors:
        raise RuntimeError(("Failures", errors))


if __name__ == "__main__":
    main()
