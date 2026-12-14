"""Separate selection from using U on the first, already-opened transfer suite.

    python scripts/study_selective_selector_transfer.py --name a282_dev --devices 0 --development --profiles 1/4 1/2 1/8 --sample_seeds 17 --execute
    python scripts/study_selective_selector_transfer.py --name a282_dev --summary selectors_282_dev --trace a220_trace

One real K context with either stratification or deletion impact. Intervene
on the minimum class allocation and the eligible set separately. Register
the actual different ordered IDs, check equality *within* each selection,
and preserve per-K traces. Shared stages cannot establish end-to-end speed.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import json
from pathlib import Path
import re
import time
from unittest.mock import patch

import pandas as pd
import torch
from torch import Tensor

import _selective_paired_run as paired
import _selective_signal as signal
import benchmark_selective_scale as scale
import queue_selective_interventions as queue
import study_selective_anchor as anchor
import study_selective_native as native
import summarize_selective_scale as report
from study_selective_bound import _bounded
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._support_value import _contest, row_value
from tabicl._model._anchor_selection import select_anchors, support_bank
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows
from tabicl.selective import AnchorClassifier


# ---- Crossed factors, with a common estimator per cell
POLICIES = ("sample", "impact", "nofloor", "value", "pure", "allvalue")
MODES = ("subset", "count", "only", "baredual", "bareresolution", "dual")
DRAW = [*paired.KEYS, "profile", "trial"]


def _choose(
    x: Tensor, y: Tensor, c: int, k: int, seed: int, limit: int, selection: str,
) -> tuple[Tensor, Tensor]:
    if selection not in POLICIES:
        raise ValueError("Unknown selector")
    if selection in ("pure", "allvalue"):
        raw = selection == "pure"
        bank = x if raw else support_bank(x, y, c, seed).bank
        rows = select_anchors(bank, y, c, k, seed, "sample" if raw else "impact")
    else:
        # Derive the quota before the influence contest. Applying an
        # independent floor to each draw can drop different majority classes.
        minimum = 2048 if selection in ("impact", "sample") else 0
        plan = AnchorPlan.build(x, y, c, k, seed, limit, "sample", minimum)
        rows = plan.ids
        if selection in ("impact", "value"):
            valid = torch.ones(len(y), device=y.device, dtype=torch.bool)
            valid[plan.probes] = False
            source = valid.nonzero().flatten()
            local = torch.searchsorted(source, rows.contiguous())
            labels = y[source].long()
            bank = support_bank(x[source], labels, c, seed)
            score = row_value(bank.bank, labels, c, "value", seed)
            rows = source[_contest(labels, local, score, seed + 17)]
    return rows, rows[:0]


class Trial:
    """One worker, no shared state between table processes."""

    def choose(self, x: Tensor, y: Tensor, c: int, k: int, seed: int, limit: int, rule: str) -> tuple:
        """Record the cost of selecting the actual ordered rows, before any compression."""
        torch.cuda.synchronize()
        start = time.perf_counter()
        rows, probes = _choose(x, y, c, k, seed, limit, rule)
        torch.cuda.synchronize()
        ms = 1000. * (time.perf_counter() - start)
        if rows.shape != (k,) or len(probes) or rows.unique().numel() != k or rows.min() < 0 or rows.max() >= len(y):
            raise ValueError("Invalid active indices")
        if rule == "sample":
            self.reference = torch.zeros(len(y), dtype=torch.bool, device=y.device)
            self.reference[rows] = True
        freq = torch.bincount(y[rows].long(), minlength=c)
        full = torch.bincount(y.long(), minlength=c)
        self.meta = dict(select_ms=ms, id_overlap=int(self.reference[rows].sum()) / k,
                         total_variation=float(.5 * (freq / k - full / len(y)).abs().sum()),
                         class_counts=json.dumps(freq.tolist()))
        return rows, probes

    def methods(
        self, args: argparse.Namespace, clf, x: Tensor, y: Tensor, seed: int, ids: Tensor, probes: Tensor,
        ledger: anchor.DeepLedger, teacher: Tensor, dense_cost: dict,
    ) -> Iterator[tuple]:
        n, c, k = len(y), clf.n_classes_, len(ids)
        query = x[n:]
        target = torch.cat((x[ids], query))
        model, config = clf.model_.icl_predictor, clf.inference_config_
        if len(probes) or args.encoder != "first":
            raise ValueError("Use the production AMP policy with zero probe slots")

        labels = y[ids][None]
        student = AnchorClassifier.from_budget(anchor.OFFICIAL, k, sample_seed=seed, device="cuda:0")
        student._fit_view(clf, args.encoder, x[:n], y, AnchorPlan(ids, probes, None, "fixed", None))
        message = student._message(target, k)
        for columns in (False, True):
            extra = student._extra(target) if columns else None
            h = tiled_rows(clf.model_, target[None], labels, config, args.encoder, extra_groups=extra)
            with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
                active = model.prepare_repr_cache(h[:, :k].clone(), labels)

            def predict(delta: Tensor | None) -> tuple[Tensor, dict]:
                def forward() -> Tensor:
                    a, q = active, h[:, k:]
                    with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
                        if delta is not None:
                            a = (a.float() + delta[:, :k]).to(a.dtype)
                            q = (q.float() + delta[:, k:]).to(q.dtype)
                        return read_context(model, a, q, c)[0].float() / clf.softmax_temperature

                return ledger.measure(forward)

            def adjust(raw: Tensor) -> Tensor:
                return student._correct(query, raw, message.scores[k:])

            if not columns:
                prior, cost = predict(None)
                yield "subset", prior, cost, self.meta
                yield "count", prior + student.shift_, cost, self.meta
                yield "only", adjust(prior), cost, self.meta
                raw, cost = predict(signal._write(h, message, "resolution")[0])
                yield "bareresolution", adjust(raw), cost, self.meta
            raw, cost = predict(message(h))
            yield "dual" if columns else "baredual", adjust(raw), cost, self.meta


# ---- Always keep true SHA identities when a policy changes
def _validate(raw: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    data = raw[raw.strategy.ne("dense")].copy()
    data[["policy_name", "arm"]] = data.strategy.str.split("_", n=1, expand=True)
    unique = data.groupby(DRAW + ["policy_name"])
    expected = {f"{p}_{m}" for p in POLICIES for m in MODES}
    if (set(data.strategy) != expected or data.duplicated(DRAW + ["strategy"]).any()
            or data.groupby(DRAW).size().ne(len(expected)).any()
            or len(data) != raw.strategy.eq("dense").sum() * len(expected)
            * len(cfg["profiles"]) * len(cfg["sample_seeds"]) or data.active_sha.isna().any()
            or unique.active_sha.nunique().ne(1).any() or unique.k.nunique().ne(1).any()
            or unique.diagnostics.nunique().ne(1).any()
            or set(data.trial) != set(cfg["sample_seeds"]) or set(data.profile) != set(cfg["profiles"])):
        raise ValueError("Incomplete selector design or inconsistent K")
    obs = data[data.arm.eq("subset")].reset_index(drop=True)
    info = pd.json_normalize(obs.diagnostics.map(json.loads))
    groups = pd.concat([obs, info], axis=1)
    counts = groups.pivot(index=DRAW, columns="policy_name", values="class_counts")
    for a, b in (("sample", "impact"), ("nofloor", "value"), ("pure", "allvalue")):
        if not counts[a].eq(counts[b]).all():
            raise ValueError("Influence contests must preserve class totals")
    # Earlier shards used a CUDA float32 reduction for a fraction with a
    # known integer numerator. Recover it only within one float32 ULP and
    # only if at most one count can correspond to that measurement.
    units = groups.id_overlap * groups.k
    exact = units.round()
    bound = groups.k * 2. ** -23
    if (bound.ge(.5).any() or not units.sub(exact).abs().le(bound).all()
            or not exact.between(0, groups.k).all()
            or not exact[groups.policy_name.eq("sample")].eq(groups.k[groups.policy_name.eq("sample")]).all()):
        raise ValueError("Invalid overlap with the fixed sample")
    groups["id_overlap_raw"] = groups.id_overlap
    groups["id_overlap_count"] = exact.astype("int64")
    groups["id_overlap"] = exact / groups.k
    return groups


def _paired(raw: pd.DataFrame) -> pd.DataFrame:
    data = raw[raw.strategy.ne("dense")].copy()
    data["point"] = data.strategy
    data["sample_seed"] = data.trial
    metrics = [*report.QUALITY, "tail_logloss"]
    output = []
    for ref in ("dense", "sample_subset", "sample_only", "sample_dual", "sample_bareresolution",
                "pure_subset", "nofloor_subset", "pure_bareresolution", "nofloor_bareresolution"):
        base = raw[raw.strategy.eq(ref)]
        keys = paired.KEYS if ref == "dense" else DRAW
        cols = [*metrics, "active_sha"]
        frame = data[data.point.ne(ref)].join(base.set_index(keys)[cols].add_prefix("ref_"),
                                               on=keys, validate="many_to_one")
        if frame.ref_auc.isna().any():
            raise ValueError("Missing reference predictions")
        for key in metrics:
            frame["d_" + key] = (frame[key] - frame["ref_" + key]) * (100 if key in ("auc", "acc") else 1)
        frame["same_rows"] = frame.active_sha.eq(frame.ref_active_sha)
        output.append(frame.assign(reference=ref, precision="amp"))
    return pd.concat(output, ignore_index=True)


def _report(args: argparse.Namespace) -> None:
    raw, header = native._read(args.name)
    source, original = native._read(args.trace)
    for path, digest in original["hashes"].items():
        if not path.endswith("step-128.ckpt") and header["hashes"].get(path) != digest:
            raise ValueError("Different encoder or reference weights")
    cfg = header["args"]
    groups = _validate(raw, cfg)
    fixed = raw[raw.strategy.str.startswith("sample_") | raw.strategy.eq("dense")]
    audit = paired._audit(fixed, source, MODES, tuple(m for m in MODES if m != "bareresolution"), cfg)
    pairs = _paired(raw)
    tables, summaries = [], []
    for (profile, long), block in pairs.groupby(["profile", pairs.n >= 16384]):
        tag = dict(profile=profile, band="long" if long else "medium")
        rows = report._tables(block.assign(slots=block.fraction, single_states=block.state_ratio,
                                             single_pairs=block.total_pairs))
        tables.append(rows.assign(**tag))
        summaries.append(report._summarize(rows, 20000).assign(**tag))
    dst = native.RUNS / args.summary
    dst.mkdir(exist_ok=False)
    for name, data in (("tables", pd.concat(tables)), ("summary", pd.concat(summaries)),
                       ("audit", audit), ("selections", groups)):
        data.to_csv(dst / f"{name}.csv", index=False, mode="x")
    print("Verified", len(raw), "records and", len(groups), "ordered support sets")


# ---- The scoped selector is used only inside one dedicated worker
def main() -> None:
    """Execute the selection grid or validate the measured identities."""
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--devices", type=int, choices=range(8), nargs="+")
    p.add_argument("--development", action="store_true")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--suites", nargs="+", choices=("longdev", "tabarena", "talent"))
    p.add_argument("--shards", type=int)
    p.add_argument("--shard", type=int)
    p.add_argument("--summary")
    p.add_argument("--trace")
    p.add_argument("--sample_seeds", type=int, nargs="+", default=[17])
    p.add_argument("--profiles", nargs="+", choices=("1/4", "1/2", "1/8"), default=["1/4"])
    p.set_defaults(
        seed=42, sample_seed=17, catalog="a53_catalog", min_train=8193, max_native=0, target=8192,
        datasets=None, ckpt=scale.OFFICIAL, tabarena_repeats=1, train_cap=0, query_cap=0, stage="cost",
        limit=4096, encoder="first", selectors=list(POLICIES), original_delta=False, reader="paired", memory="wide",
    )
    args = p.parse_args()
    names = (args.name, args.summary, args.trace)
    if (not all(re.fullmatch("[a-zA-Z0-9_-]+", n) for n in names if n is not None)
            or sum(n is not None for n in names[1:]) not in (0, 2)
            or not set(args.sample_seeds) <= {17, 71, 209, 312, 873}
            or any(len(v) != len(set(v)) for v in [args.profiles, args.sample_seeds])):
        p.error("Invalid experiment")
    if args.summary:
        _report(args)
    elif args.shard is not None:
        if not args.suites or not args.shards or not 0 <= args.shard < args.shards:
            p.error("Invalid task assignment")
        trial = Trial()
        with _bounded(), patch.object(paired.study, "_choose", trial.choose):
            paired._run(args, trial.methods, [Path(__file__), Path(signal.__file__)])
    else:
        if (not args.devices or len(set(args.devices)) != len(args.devices)
                or (native.LOGS / args.name).exists() or (scale.RESULTS / args.name).exists()):
            p.error("Use a fresh name and distinct devices")
        plan = queue._plan(args)
        for _, _, _, command, _, _ in plan:
            if Path(command[2]).name != "profile_selective_transfer.py":
                raise ValueError("Unrecognized launcher plan")
            command[2] = str(Path(__file__).resolve())
            command.extend(["--sample_seeds", *map(str, args.sample_seeds), "--profiles", *args.profiles])
        args.stage = Path(__file__).stem
        print(args.stage, len(plan), "processes", args.devices, flush=True)
        if args.execute:
            raise SystemExit(queue._execute(args, plan))


if __name__ == "__main__":
    main()
