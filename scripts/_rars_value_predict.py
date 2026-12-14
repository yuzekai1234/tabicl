"""Strictly paired native inference for study_rars_value.py on the A800.

The prediction functions have no test-target argument. Every ablation starts at
one shared frozen context per draw. The only point that takes test outcomes is
the final scoring routine. Private logits on the server permit isolated replay.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from _rars_value_write import Head, components, controls, decode, encoded, open_heads, prior
from compare_selective_paper import bench
from study_rars_value import BASE, fingerprint, phase, receiver_order, restricted


# ---- Shared native path
def collapse(heads: list[Head], logits: list[Tensor] | None = None) -> Tensor:
    """Gather class logits in the original vocabulary under the same code."""
    fields = [h.raw for h in heads] if logits is None else logits
    return sum(x[:, h.mapping] for h, x in zip(heads, fields))


def _neural(heads: list[Head]) -> int:
    return int(sum(sum(h.ctx.cost.values()) for h in heads))


def _geometry(prior0: Tensor, written: Tensor, direct: Tensor) -> list:
    # Query-only, post-prediction diagnostic. No fitting or change to a scored prediction.
    def centered(t: Tensor) -> Tensor:
        t = t.double()
        return (t - t.mean(1, keepdim=True)).flatten()
    x, y, z = map(centered, (prior0, written, direct))
    v = torch.stack((y - x, z - x, x))
    return ((v @ v.T) / x.numel()).cpu().tolist()


def _paired(
    heads: list[Head],
    target: Tensor,
    visible: Tensor,
    state: dict,
    order: Tensor,
    detailed: bool,
) -> tuple[dict, dict]:
    """Evaluate both paths against a single fixed likelihood and prevalence correction."""
    z, m = state["z"].cuda(), state["m"].cuda()
    if fingerprint(z, m) != state["evidence"]:
        raise ValueError("Calibration digest changed")
    k = len(target)
    direct = state["out"].cuda() if "out" in state else z[k:]
    if direct.shape != z[k:].shape or m.shape[:2] != z.shape or m.size(2) != 7:
        raise ValueError("Wrong likelihood dimensions")
    charges = {}
    mapped, shifts = {}, []
    for i, h in enumerate(heads):
        shift = prior(h.mapping[visible], h.mapping[target], h.table.c)
        shifts.append(shift)
        mapped.setdefault("off", []).append(h.raw + shift)
        with phase(charges, f"head{i}"):
            p = (z - prior(visible, target, z.size(1))).softmax(1)
            mean, resid = components(h, target, p, m, order)
            both = mean + resid
        variants = {"on": both}
        if detailed:
            variants.update(controls(mean, resid, order))
        for name, u in variants.items():
            result = h.ctx.evaluate(.25 * u[None])
            if result.k != k or result.key != h.ctx.key or result.cost != h.ctx.cost:
                raise ValueError("Native cost, IDs or ordering changed")
            mapped.setdefault(name, []).append(result.logits + shift)
        del variants, mean, resid, both
    outputs = dict(prior=collapse(heads, mapped["off"]), write=collapse(heads, mapped["on"]), direct=direct)
    for tag, fields in mapped.items():
        label = {"off": "late", "on": "proposed"}.get(tag, tag)
        outputs[label] = decode(heads, fields, direct, .60)
        if detailed and tag in ("off", "on"):
            for weight in (50, 55, 65, 70, 75, 80):
                outputs[f"{label}{weight}"] = decode(heads, fields, direct, weight * .01)
    record = dict(evidence=state["evidence"], output=fingerprint(direct), prior=fingerprint(*shifts),
                  write=charges, weight=.60)
    if detailed:
        record["gram"] = _geometry(outputs["prior"], outputs["write"], outputs["direct"])
    return outputs, record


def _validate(data: dict, labels: Tensor, meta: dict) -> tuple[Tensor, Tensor]:
    ids, order = data["ids"].cuda(), data["order"].cuda()
    seed = bench._seed(meta["dataset"], meta["split"], data["trial"])
    if (data["seed"] != seed or len(ids) != (len(labels) + 3) // 4 or
            not torch.all(ids[1:] > ids[:-1]) or ids.min() < 0 or ids.max() >= len(labels)):
        raise ValueError("Row selection mismatch")
    if data["assigned"] != fingerprint(ids) or data["folds"] != fingerprint(order):
        raise ValueError("Active row or fold digest changed")
    if not torch.equal(receiver_order(ids, seed), order):
        raise ValueError("Different order of the calibration folds")
    return ids, order


def _raw(views: list, ids: Tensor) -> tuple[Tensor, int]:
    heads = open_heads(views, ids)
    return collapse(heads), _neural(heads)


def references(old: list, views: list, labels: Tensor) -> tuple[dict, int]:
    """Recompute the full native reference once per split, before any scoring."""
    all_rows = torch.arange(len(labels), device=labels.device)
    base, cost = _raw(old, all_rows)
    alt, cost2 = (base, cost) if len(views) == 1 else _raw(views, all_rows)
    if cost != cost2:
        raise ValueError("Changed full context computation across code controls")
    return dict(full=base, full_sparse=alt), cost


def predict(
    parent: str,
    views: list,
    old: list,
    labels: Tensor,
    data: dict,
    meta: dict,
) -> tuple[dict, dict]:
    """Return unscored logits and a complete matching and cost certificate."""
    ids, order = _validate(data, labels, meta)
    heads = open_heads(views, ids)
    raw = collapse(heads)
    out = dict(raw=raw)
    row = {k: data[k] for k in ("trial", "seed", "assigned", "folds", "swaps", "change")}
    row.update(k=len(ids), original_ids=heads[0].ctx.key, code=fingerprint(*(h.mapping for h in heads)),
               neural=_neural(heads), raw_hash=fingerprint(raw))
    if parent == "main":
        base = data["initial"].cuda()
        if not torch.equal(torch.bincount(labels[ids]), torch.bincount(labels[base])):
            raise ValueError("Class quota changed")
        out["initial"], bill = _raw(views, base)
        if bill != row["neural"]:
            raise ValueError("Selection baseline cost mismatch")
        out["raw_legacy"] = raw if len(views) == 1 else _raw(old, ids)[0]
        row["initial_hash"] = fingerprint(base)
        row.update(costs=data["costs"], cold=data["cold"], trees=data["trees"])
        for key in ("both", "cat"):
            scores, row[key] = _paired(heads, labels[ids], labels, data[key], order, key == "both")
            tag = "" if key == "both" else key + "_"
            out.update({tag + name: value for name, value in scores.items()})
    else:
        from _rars_value_access import scopes
        row.update(bins=data["bins"], scopes={})
        for tag, scope in scopes(ids, len(labels), data["seed"]).items():
            state = data[tag]
            if state["scope"] != fingerprint(scope) or state["limit"] != len(scope):
                raise ValueError("Nested read scope changed")
            values, report = _paired(heads, labels[ids], labels[scope], state, order, False)
            for field in ("scope", "limit", "costs", "trees", "splits"):
                report[field] = state[field]
            row["scopes"][tag] = report
            out.update({tag + "_" + name: value for name, value in values.items()})
    if row["raw_hash"] != fingerprint(collapse(heads)):
        raise ValueError("Mutated native control")
    return out, row


# ---- Private replay and metric boundary
def _archive(folder: Path, key: str, out: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / f"{key}.pt"
    saved = {k: t.cpu() for k, t in out.items() if k in ("full", "raw", "write", "prior", "direct", "proposed", "late")
             or k.endswith(("_proposed", "_late"))}
    if final.exists():
        return
    temp = folder / f".{key}.{os.getpid()}.partial"
    torch.save(saved, temp)
    os.link(temp, final)
    temp.unlink()


def score(parent: str, old: list, labels: Tensor, classes: np.ndarray, truth: np.ndarray, evidence: dict) -> list:
    """Measure the entire set of prespecified arms. Do not select any variant here."""
    meta = evidence["meta"]
    views = encoded(old, labels, len(classes))
    refs, full_cost = {}, None
    if parent == "main":
        with restricted(meta["n"] + meta["q"] >= 60000):
            refs, full_cost = references(old, views, labels)
    rows = []
    for data in evidence["rows"]:
        with restricted(meta["n"] * meta["c"] >= 1_000_000):
            results, row = predict(parent, views, old, labels, data, meta)
        results.update(refs)
        key = f"{meta['idx']}_{row['trial']}"
        _archive(BASE / "logits" / parent, key, results)
        metrics = {}
        for name, z in results.items():
            prob = z.softmax(1).cpu().numpy()
            if not np.isfinite(prob).all():
                raise ValueError("Nonfinite probability")
            measured = bench.metrics(truth, classes, prob, classes)
            metrics[name] = {k: float(v) if np.isfinite(v) else None for k, v in measured.items()}
        rows.append(dict(**row, full_cost=full_cost, metrics=metrics))
        del results
    return rows
