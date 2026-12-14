"""Post-lock internal comparisons only. Never used to alter the official main protocol.

    RARS_LAB=study_rars_omission bash scripts/run_rars_lab.sh compact1 4 compact \
        --panel bins1 --args population1 shells1 --source GC+NV+EBH+R:cat GC+NV+EBH:cat
    RARS_LAB=study_rars_omission bash scripts/run_rars_lab.sh residual1 4 residual \
        --panel bins1 --args population1 shells1 --source GNCERB:both

A = ordered quarter, U = complement. The classifier receives only a supplied
field of training-only sufficient statistics. Transfers never see held-out y.
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor

import _rars_lab as lab
import _rars_probe as probe
from _rars_families import compare, heads
from _rars_lab import RUNS, View
from _rars_latin import encoding, soft
from _rars_law import separate
from _rars_map import center
from _rars_population import context, load_checked
from _rars_prune import read
from _rars_quota import prior
from _rars_shells import observations
from _rars_unpool import rescale
from _rars_value_fit import calibrate, pooled


# ---- Reuse train-only measurements. A cache key includes support identity and split.
def augment(
    data: dict, idx: int, name: str, source: str, inputs: tuple,
) -> None:
    """Use the exact same NCA metric and create class counts on Hamming shells."""
    if source == "create":
        extra = observations(data)
        torch.save(dict(observations=extra, key=data["meta"]["key"], assigned=data["meta"]["assigned"]),
                   RUNS / name / f"{idx}.pt")
    elif source == "skip":
        return
    else:
        extra = load_checked(source, data, idx)["observations"]
    for current, cols in zip(inputs, extra):
        current.update(cols)
        current["S"] = torch.cat((current["V"], current["H"]), 2)


def fit(parts: tuple, source: str, y: Tensor, u: Tensor, order: Tensor) -> tuple[Tensor, Tensor]:
    """Use a common kernel for measurements and a single class-logit estimator per fold."""
    pattern, tree, *dual = source.split(":")
    design = read(*parts, pattern, tree)
    if dual:
        if dual != ["dual"]:
            raise ValueError(source)
        readout = calibrate(y, u, order, *design).combine()
    else:
        readout = pooled(y, u, order, *design)
    return readout.logits, readout.parts[:, :, :-1] if tree == "none" else readout.parts


# ---- Isolate covariance shared by native context and transferred scores.
def visible(h: Tensor, x: Tensor, order: Tensor) -> dict[str, Tensor]:
    """Cross-covariance directions from real support only, used identically for A and Q."""
    k, d = len(order), x.shape[1]
    out = {key: torch.empty_like(h) for key in ("projection", "axis", "ridge", "isometry")}
    for fit, dst in [(s, s) for s in order.tensor_split(2)] + [(order, slice(k, None))]:
        mu, nu = x[fit].mean(0), h[fit].mean(0)
        a, b = x[fit] - mu, h[fit] - nu
        query = x[dst] - mu
        gram = a.T @ a / len(fit)
        cross = a.T @ b / len(fit)
        scale = gram.diagonal().mean().clamp_min(1.e-8)
        eye = torch.eye(d, device=x.device)
        gain = torch.linalg.solve(gram + scale * eye, cross)
        linear = torch.linalg.solve(gram + .01 * scale * eye, cross)
        cov = cross @ cross.T
        w, v = torch.linalg.eigh(cov)
        inv = (w.clamp_min(0.) + .01 * w.mean().clamp_min(1.e-8)).rsqrt()
        polar = (v * inv) @ (v.T @ cross)
        out["projection"][dst] = query @ linear
        out["axis"][dst] = query @ cross
        out["ridge"][dst] = query @ gain
        out["isometry"][dst] = query @ polar
    return out


def candidates(v: View, y: Tensor, p: Tensor, m: Tensor, order: Tensor) -> dict[str, Tensor]:
    """Compare attenuating an existing affinity to adding new receiver metadata at matched strength."""
    mu, rho, detail, _, ref = separate(v, y, p, m, order)
    t = center(v.project(p).clamp_min(.0001).log())
    h = v.h[0].float()
    mixed = mu + rho
    out = {"current": mixed}
    for coordinate, state in (("x", h), ("xy", torch.cat((v.active[0], v.h[0, v.k:])).float())):
        a = visible(state, t, order)
        b = visible(state, detail.flatten(1), order)
        for tag in a:
            first, last = rescale(a[tag], ref, order), rescale(b[tag], ref, order)
            name = coordinate + "_" + tag
            change = first + last
            out[name + "_half"] = mixed - .5 * change
            if tag in ("ridge", "isometry"):
                out[name + "_remove"] = -change
                out[name + "_positive"] = mixed + .5 * change
                out[name + "_norm"] = rescale(mixed - .5 * change, mixed, order)
                out[name + "_strong"] = mixed - change
                out[name + "_consensus"] = mixed - .5 * first
                out[name + "_factor"] = mixed - .5 * last
    return out


def transport(
    vs: list[View],
    labels: Tensor,
    ids: Tensor,
    order: Tensor,
    z: Tensor,
    m: Tensor,
    base: list[Tensor],
) -> dict:
    """The same direct predictor receives exactly the same signed evidence as every written path."""
    p = (z - prior(labels, ids, z.size(1))).softmax(1)
    scores = {"off": base}
    for v in vs:
        adjust = prior(v.y, ids, v.c)
        for tag, message in candidates(v, labels[ids], p, m, order).items():
            scores.setdefault(tag, []).append(v.forward(.25 * message[None]) + adjust)
    out = {}
    for name, value in scores.items():
        out[f"only/{name}"] = sum(x[:, v.mapping] for v, x in zip(vs, value))
        for w in (50, 60, 70):
            out[f"{w}/{name}"] = soft(vs, value, z[len(ids):], .01 * w)
    return out


# ---- Training-only study
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Use nested study panels, entirely independent of official evaluation inputs."""
    u, y, order, *parts = context(data, args.args[0], idx)
    labels, ids = data["labels"], data["ids"]
    if len(vs) > 1:
        vs = encoding(vs, data, model, raw, "sparse")
    baseline = heads(vs, ids)
    augment(data, idx, args.name, args.args[1], parts)
    out = {}
    for source in args.source:
        z, m = fit(parts, source, y, u, order)
        if args.mode == "residual":
            result = transport(vs, labels, ids, order, z, m, baseline)
        else:
            result = compare(vs, labels, ids, z, m, order, baseline)
        for key, value in result.items():
            out[source + "/" + key] = value
    return out


if __name__ == "__main__":
    probe.STUDIES.update(compact="study_rars_omission", residual="study_rars_omission")
    lab.main()
