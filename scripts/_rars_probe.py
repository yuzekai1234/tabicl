"""Pre-ICL interventions on fixed development states. Use via run_rars_lab.sh.

    bash scripts/run_rars_lab.sh geom1 8 geometry --source cat extra sparse joint

Screening scores deliberately exclude logit mixing unless a method name begins
with late or plus. Every delta is fitted without access to internal query outcomes.
"""

from __future__ import annotations

import argparse
from importlib import import_module
from collections import Counter
from typing import Iterator

import torch
from torch import Tensor

import _rars_lab as lab
from _rars_lab import RUNS, View
from _selective_signal import _strength
from tabicl._model._anchor_posterior import Pullback


def _center(x: Tensor) -> Tensor:
    return x - x.mean(-1, keepdim=True)


def _rms(x: Tensor) -> Tensor:
    return x.square().sum(-1).mean().clamp_min(1.e-12).sqrt()


def _geom(h: Tensor, z: Tensor, k: int) -> dict[str, Tensor]:
    """Contrast old inverse readout, aligned moment shifts and residual subspace replacement."""
    h = h.float() - h[:k].float().mean(0)
    p, z = z.softmax(1), _center(z)
    gain = _strength(z[:k]).sqrt()
    zp = p - p[:k].mean(0)
    zc = z - z[:k].mean(0)
    result = {}
    for name, t in (("log", zc), ("prob", zp)):
        src, target = h[:k], t[:k]
        pull = Pullback.fit(src, target)
        delta = pull.message(h, t)
        if name == "log":
            result["legacy"] = .5 * gain * delta
            result["twice"] = gain * delta
            result["plain"] = delta
            result["mean"] = t @ torch.linalg.solve(target.T @ target + torch.eye(t.shape[1], device=t.device)
                                                   * (target.square().sum() / t.shape[1] * .1 + .0001), target.T @ src)
        else:
            result["prob"] = gain * delta
        cross = (target.T @ src) / k
        gram = cross @ cross.T
        vals, vec = torch.linalg.eigh(gram)
        axes = (vec * (vals.clamp_min(0) + .01 * vals.mean().clamp_min(1.e-7)).rsqrt()) @ (vec.T @ cross)
        before = h @ axes.T
        new = t * (_rms(before[:k]) / _rms(target))
        result[name + "_align"] = (new - before) @ axes
        result[name + "_add"] = gain * new @ axes
        result[name + "_wide"] = (new * (1 + gain) - before) @ axes
        result[name + "_gram"] = (t @ axes) * (.35 * _rms(src) * gain / _rms(target))
    return result


def transforms(v: View, z: Tensor, order: Tensor | None) -> Iterator[tuple[str, Tensor]]:
    """Cross-fitted interventions stay inside their receiving fold. One common map for queries."""
    k = v.k
    h = v.h[0]
    deltas = _geom(h, z, k)
    if order is not None:
        for part in order.tensor_split(2):
            sub = _geom(h[part], z[part], len(part))
            for name, tensor in deltas.items():
                tensor[part] = sub[name]
    for name, tensor in deltas.items():
        yield name, tensor[None]


def _source(bank: dict, source: str, k: int) -> tuple[Tensor, Tensor | None]:
    if source == "joint":
        return bank["joint"], bank["order"]
    if source.startswith("mix"):
        idx = int(source[3:])
        return torch.cat((bank["u"][:k, :, idx], bank["full"][:, :, idx])), None
    if source in ("cat", "extra"):
        return bank["u"][:, :, int(source == "extra")], None
    if source == "kernel":
        return bank["u"][:, :, -2], None
    raise ValueError(source)


def _geometry(source: str, vs: list[View], bank: dict, raw: Tensor) -> dict:
    k = vs[0].k
    out = Counter()
    if source == "sparse":
        shallow = sum(d["s"][k:, v.mapping] for d, v in zip(bank["sparse"], vs))
    else:
        joined, order = _source(bank, source, k)
        shallow = joined[k:]
    for i, v in enumerate(vs):
        if source == "sparse":
            s = bank["sparse"][i]
            z, order = s["s"], s["order"]
        else:
            z = joined
        for name, change in transforms(v, z, order):
            out[name] += v.forward(change)[:, v.mapping]
        if len(vs) == 2 and source != "sparse":
            digit = v.project(z.softmax(1)).clamp_min(1.e-9).log()
            for name, change in transforms(v, digit, order):
                if name in ("legacy", "log_align", "prob_wide"):
                    out["digit_" + name] += v.forward(change)[:, v.mapping]
    out["alone"] = shallow
    for p in (.25, .5, .75):
        out["late" + str(int(p*100))] = raw.lerp(shallow, p)
        out["plus" + str(int(p*100))] = out["legacy"].lerp(shallow, p)
    return {source + "/" + key: value for key, value in out.items()}


def inputs(args: argparse.Namespace, idx: int, data: dict) -> dict:
    """Require exactly the same rows and ordering for all interventions."""
    bank = torch.load(RUNS / args.evidence / f"{idx}.pt", weights_only=True, map_location="cuda")
    for key in ("key", "assigned"):
        if data["meta"][key] != bank[key]:
            raise ValueError(("Mismatched cache", idx, key))
    return bank


# ---- Named studies. Each worker loads the requested intervention only.
STUDIES = {
    "cotangent": "_rars_cotangent",
    "single": "_rars_single",
    "single_stress": "_rars_single",
    "shells": "_rars_shells",
    "prune": "_rars_prune",
    "dual": "_rars_dual",
    "dual_exchange": "_rars_dual",
    "smoother": "_rars_smoother",
    "conditional_modes": "_rars_conditional_modes",
    "junction": "_rars_junction",
    "integral": "_rars_integral",
    "population": "_rars_population",
    "whiten": "_rars_whiten",
    "families": "_rars_families",
    "control": "_rars_control",
    "control_basis": "_rars_control",
    "pressure": "_rars_pressure",
    "bridge": "_rars_bridge",
    "jet": "_rars_jet",
    "fidelity": "_rars_fidelity",
    "bayes": "_rars_bayes",
    "order": "_rars_order",
    "visible": "_rars_visible",
    "nested": "_rars_nested",
    "innovation_kernel": "_rars_innovation_kernel",
    "honest": "_rars_honest",
    "influence": "_rars_influence",
    "local_lift": "_rars_local_lift",
    "cycle": "_rars_cycle",
    "orbit": "_rars_orbit",
    "branch": "_rars_branch",
    "law": "_rars_law",
    "inside": "_rars_inside",
    "witness": "_rars_witness",
    "latin": "_rars_latin",
    "curve": "_rars_curve",
    "pilot": "_rars_pilot",
    "fisher": "_rars_fisher",
    "trim": "_rars_trim",
    "measure": "_rars_measure",
    "parcel": "_rars_parcel",
    "rotate_read": "_rars_rotate_read",
    "induce": "_rars_induce",
    "joint_fit": "_rars_joint_fit",
    "sufficient": "_rars_sufficient",
    "precondition": "_rars_precondition",
    "remainder": "_rars_remainder",
    "marginal": "_rars_marginal",
    "odds": "_rars_likelihood",
    "risk": "_rars_risk",
    "unpool": "_rars_unpool",
    "trajectory": "_rars_trajectory",
    "relay": "_rars_relay",
    "jacobian": "_rars_tangent_kernel",
    "heads": "_rars_channels",
    "tilt": "_rars_tilt",
    "rebank": "_rars_rebank",
    "prefix": "_rars_prefix",
    "gain": "_rars_gain",
    "conditional": "_rars_conditional",
    "transport": "_rars_transport",
    "post": "_rars_post",
    "divergence": "_rars_divergence",
    "warp": "_rars_warp",
    "partition": "_rars_partition",
    "affinity": "_rars_bilinear",
    "joint_affinity": "_rars_bilinear",
    "duplicates": "_rars_refit",
    "update": "_rars_refit",
    "elliptic": "_rars_elliptic",
    "reduce": "_rars_reduce",
    "ablate_read": "_rars_reduce",
    "copula": "_rars_dependence",
    "resolvent": "_rars_resolvent",
    "primitive": "_rars_resolvent",
    "balance": "_rars_balance",
    "soft": "_rars_soft",
    "split": "_rars_split",
    "quota": "_rars_quota",
    "moments": "_rars_moments",
    "expert": "_rars_expert",
    "consensus": "_rars_consensus",
    "factor": "_rars_factor",
    "channel": "_rars_fusion",
    "tangent": "_rars_tangent",
    "paired": "_rars_paired",
    "bind": "_rars_binding",
    "maxmarg": "_rars_maxmarg",
    "innovation": "_rars_innovation",
    "projection_bridge": "_rars_innovation",
    "lift": "_rars_counter2",
    "render": "_rars_counter2",
    "bins": "_rars_accum",
    "counter": "_rars_native",
    "signature": "_rars_native",
    "encoding": "_rars_labelcode",
    "native": "_rars_design",
    "append": "_rars_design",
    "label": "_rars_field",
    "attention": "_rars_field",
    "kernel": "_rars_kernel",
    "direct": "_rars_transfer",
    "residual": "_rars_transfer",
    "blocks": "_rars_concept",
    "notree": "_rars_concept",
    "map": "_rars_map",
    "project": "_rars_inject",
    "value": "_rars_inject",
    "location": "_rars_inject",
    "density": "_rars_density",
    "vo": "_rars_basis",
    "basis": "_rars_basis",
    "energy": "_rars_energy",
    "layers": "_rars_rewrite",
    "codes": "_rars_rewrite",
    "orientation": "_rars_sketch",
    "roles": "_rars_sketch",
    "transforms": "_rars_sketch",
    "surface": "_rars_surface",
    "frontier": "_rars_spread",
    "codeset": "_rars_spread",
    "calibration": "_rars_tune",
    "cross": "_rars_tune",
    "sample": "_rars_selection_study",
    "selected": "_rars_selection_study",
    "depth": "_rars_link",
    "pairs": "_rars_link",
    "roles_depth": "_rars_link",
}


def probe(args: argparse.Namespace, idx: int, data: dict, model, temp: float) -> dict:
    """Test each requested signal on the same internal validation queries."""
    vs = list(lab.unpack(data, model, temp))
    out = {key: sum(item[key][:, item["mapping"]] for item in data["views"]) for key in ("raw", "full")}
    if args.mode == "geometry":
        bank = inputs(args, idx, data)
        for source in args.source:
            out.update(_geometry(source, vs, bank, out["raw"]))
    else:
        module = import_module(STUDIES[args.mode])
        out.update(module.study(args, idx, data, model, vs, out["raw"]))
    return dict(**data["meta"], scores=lab.metrics(out, data["actual"]))
