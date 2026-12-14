"""Predeclared single-fit alternatives for study_rars_compact.py.

All variants use the same original IDs, ordered context, class mapping and
tree measurements (where present). N and V reuse a single distance matrix.
No trial outcome enters a feature, calibration or intervention.
"""

from __future__ import annotations

import os

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_shells import cells
from _rars_value_fit import Readout, pooled
from _rars_value_predict import collapse
from _rars_value_read import Work, measurements
from _rars_value_selection import select
from _rars_value_write import Head, _scale, components, controls, decode, encoded, open_heads, prior
from compare_selective_paper import SEEDS, bench
from study_rars_compact import FOLDER, bank_inputs
from study_rars_value import fingerprint, phase, receiver_order, restricted
from tabicl._model._anchor_metric import SupportMap
from tabicl._model._metric import MetricMemory

VARIANTS = {
    "compact": (("GC", "NV", "EBH", "R"), "T"),
    "lean": (("GC", "NV", "EBH"), "T"),
    "nonparametric": (("GC", "NV", "EBH", "R"), ""),
    "forest": (("GC", "NV", "EBH", "R"), "TX"),
    "without_shell": (("GC", "N", "EB", "R"), "T"),
    "plain": (tuple("GNCERB"), "T"),
}


# ---- Nested mass and rank contrasts of one metric
def _center(x: Tensor) -> Tensor:
    return x - x.mean(1, keepdim=True)


def _votes(cls: Tensor, weight: Tensor, c: int, ordered: bool) -> Tensor:
    if not ordered:
        return weight.new_zeros(len(cls), c).scatter_add_(1, cls, weight)
    # A deterministic, fixed-length reduction over at most 64 neighbors.
    mask = torch.arange(c, device=cls.device)[:, None] == cls[:, None, :]
    return torch.where(mask, weight[:, None, :], 0.).sum(2)


def metric(
    x: Tensor, y: Tensor, dest: Tensor, c: int, seed: int, *, ordered: bool = False,
) -> dict[str, Tensor]:
    """Compute thermal and rank-neighborhood statistics from one set of distances."""
    mapping = SupportMap.fit(x, "hybrid")
    state = MetricMemory.fit(mapping.apply(x), y, c, seed, steps=16)
    scale = state.precision.float().clamp_min(1.e-8).sqrt()
    b = ((mapping.apply(dest).float() - state.mean) / state.scale).clamp(-6., 6.) * scale
    gen = torch.Generator(device=x.device).manual_seed(411)
    index = torch.randperm(len(x), generator=gen, device=x.device)[:24576]
    bank, ref = (state.bank * scale)[index], y[index]
    hot = F.one_hot(ref, c).float()
    prior0 = (hot.sum(0) + .5) / (len(hot) + .5 * c)
    prior1 = (torch.bincount(ref, minlength=c) + 1.) / (len(ref) + c)
    masses, ranks = [], []
    for q in b.split(512):
        d = (q.square().sum(1, keepdim=True) + bank.square().sum(1) - 2 * (q @ bank.T)).clamp_min(0)
        base = d.min(1, keepdim=True).values
        h = (d.mean(1, keepdim=True) - base).clamp_min(.00001)
        thermal = []
        for rate in (1., 4., 16., 64., 256.):
            value = ((base - d) * (rate / h)).exp() @ hot
            thermal.append(_center((value + prior0).log()))
        masses.append(torch.stack(thermal, -1))
        val, ids = d.topk(min(64, len(bank)), largest=False)
        cls = ref[ids]
        local = []
        for rank in (1, 4, 16, 64):
            total = val.new_zeros(len(q), c).scatter_add_(1, cls[:, :rank], torch.ones_like(val[:, :rank]))
            local.append((total + prior1).log())
        relative = (val[:, :1] + 1.e-5) / (val + 1.e-5)
        for power in (1., 2.):
            vote = _votes(cls, relative.pow(power), c, ordered)
            local.append((vote + prior1).log())
        nearest = val[:, -1:].expand(-1, c).clone().scatter_reduce_(1, cls, val, reduce="amin")
        local.append(-(nearest + 1.e-5).log())
        ranks.append(_center(torch.stack(local, 2)))
    return dict(N=torch.cat(masses), V=torch.cat(ranks))


def observe(
    x: Tensor, y: Tensor, dest: Tensor, c: int, seed: int, tree: dict, key: str, phases: dict, role: str,
) -> dict:
    """Reject changed reference sets or destination rows even when all array shapes match."""
    if tree["key"] != key or tree["features"] != fingerprint(x, y, dest):
        raise ValueError(("Mismatched training population", role))
    if tree["fit"] != len(x) or tree["dest"] != len(dest):
        raise ValueError("Wrong cached tree size")
    with phase(phases, role + "_base"):
        signals = measurements(x, y, dest, c, seed, "GCEB", Work())
    with phase(phases, role + "_metric"):
        signals.update(metric(x, y, dest, c, seed))
    with phase(phases, role + "_shell"):
        signals["H"] = cells(x, y, dest, c)["H"]
    with phase(phases, role + "_kernel"):
        signals.update(measurements(x, y, dest, c, seed, "R", Work()))
    phases[role + "_trees"] = tree["cost"]
    signals.update({k: v.cuda() for k, v in tree["values"].items()})
    return signals


def _groups(obs: dict, pattern: tuple, tree: str) -> list[Tensor]:
    features = [torch.cat([obs[k] for k in bundle], 2) for bundle in pattern]
    extra = torch.cat([obs[k] for k in tree], 2) if tree else features[0][..., :0]
    return features + [extra]


def _fields(
    x: Tensor, y: Tensor, q: Tensor, ids: Tensor, seed: int, c: int, bank: dict, idx: int, meta: dict, stages: dict,
) -> tuple[Tensor, list[dict], list]:
    raw, u, dest, folds = bank_inputs(x, y, q, ids, seed)
    key = fingerprint(ids)
    anchor = 1 + 4 * idx
    bills = [bank[0]["trees"], bank[anchor]["trees"]]
    whole = observe(x, y, q, c, seed, bank[0], meta["features"], stages, "whole")
    active = observe(raw, u, dest, c, seed, bank[anchor], key, stages, "active")
    other = {}
    for j, recv in enumerate(folds):
        fit = torch.cat([r for k, r in enumerate(folds) if j != k])
        held = bank[anchor + 1 + j]
        bills.append(held["trees"])
        record = observe(raw[fit], u[fit], raw[recv], c, seed, held, key, stages, f"fold{j}")
        for name, value in record.items():
            if name not in other:
                other[name] = value.new_empty(len(u), c, value.size(2))
            other[name][recv] = value
        del record
    return u, [active, other, whole], bills


# ---- Fixed late score and controlled representation
def intervention(
    heads: list[Head],
    full: Tensor,
    target: Tensor,
    order: Tensor,
    score: Readout,
    detail: bool,
) -> tuple[dict, dict]:
    """Compare against the same strong direct estimate in every candidate."""
    c, k = score.logits.size(1), len(target)
    direct = score.logits[k:]
    shift = prior(full, target, c)
    prob = (score.logits - shift).softmax(1)
    stages, predicted = {}, {}
    for j, h in enumerate(heads):
        adj = prior(h.mapping[full], h.mapping[target], h.table.c)
        predicted.setdefault("late", []).append(h.raw + adj)
        with phase(stages, f"head{j}"):
            first, last = components(h, target, prob, score.parts, order)
            both = first + last
        options = {"proposed": both}
        if detail:
            fields = controls(first, last, order)
            options.update(common=first, factor=last, norm=_scale(first, both, order), shuffled=fields["shuffled"])
            del fields
        for name, delta in options.items():
            value = h.ctx.evaluate(.25 * delta[None])
            if value.key != h.ctx.key or value.k != k or h.ctx.cost != value.cost:
                raise ValueError("Intervention changed native trace")
            predicted.setdefault(name, []).append(value.logits + adj)
        del options, first, last, both
    outputs = dict(direct=direct, write=collapse(heads, predicted["proposed"]))
    for tag, values in predicted.items():
        outputs[tag] = decode(heads, values, direct, .60)
        if tag in ("late", "proposed"):
            outputs[tag+"65"] = decode(heads, values, direct, .65)
    certificate = dict(write=stages, field=fingerprint(score.logits, score.parts), output=fingerprint(direct),
                       direct_weight=.60, auxiliary_weight=.65, groups=int(score.parts.size(2)))
    return outputs, certificate


def predict_all(
    draw: int, trial: int, meta: dict, views: list, labels: Tensor, bank: dict,
) -> tuple[dict, dict]:
    """Compute all locked variants on one selection. Refit each calibration after pruning."""
    seed = bench._seed(meta["dataset"], meta["split"], trial)
    x, q, c = views[0][0].x.float(), views[0][0].query.float(), meta["c"]
    choice = select(x, labels, seed)
    ids = choice.ids
    order = receiver_order(ids, seed)
    stages = {}
    u, obs, bills = _fields(x, labels, q, ids, seed, c, bank, draw, meta, stages)
    heads = open_heads(views, ids)
    raw = collapse(heads)
    costs = dict(stages=stages, selection=int(choice.matrix), trees=bills)
    report = dict(trial=trial, seed=seed, assigned=fingerprint(ids), folds=fingerprint(order),
                  raw_hash=fingerprint(raw), code=fingerprint(*(h.mapping for h in heads)),
                  neural=sum(sum(h.ctx.cost.values()) for h in heads), k=len(ids), **costs)
    outputs = dict(raw=raw)
    for tag, (pattern, tree) in VARIANTS.items():
        with restricted(len(labels) * c >= 1_000_000), phase(stages, tag):
            design = [_groups(block, pattern, tree) for block in obs]
            fit = pooled(labels[ids], u, order, *design)
            if not tree:
                fit = Readout(fit.logits, fit.parts[..., :-1])
            del design
        values, report[tag] = intervention(heads, labels, labels[ids], order, fit, tag == "compact")
        outputs.update({tag+"_"+name: field for name, field in values.items()})
        del fit, values
    return outputs, report


def evaluate(
    meta: dict, old: list, labels: Tensor, classes: np.ndarray, truth: np.ndarray, bank: dict,
) -> list[dict]:
    """Store fixed logits before scoring. The query labels are unavailable to predict_all."""
    views = encoded(old, labels, len(classes))
    rows = []
    folder = FOLDER / "logits"
    folder.mkdir(parents=True, exist_ok=True)
    for draw, trial in enumerate(SEEDS):
        output, report = predict_all(draw, trial, meta, views, labels, bank)
        path = folder / f"{meta['idx']}_{trial}.pt"
        if not path.exists():
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            keep = {k: v.cpu() for k, v in output.items() if k.endswith(("_late", "_proposed")) or k == "raw"}
            torch.save(keep, tmp)
            os.link(tmp, path)
            tmp.unlink()
        scores = {}
        for name, value in output.items():
            if not torch.isfinite(value).all():
                raise ValueError(("Nonfinite score", name))
            scores[name] = bench.metrics(truth, classes, value.softmax(1).cpu().numpy(), classes)
        rows.append(dict(**report, metrics=scores))
        del output
    return rows
