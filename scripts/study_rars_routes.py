"""Train-only classification interventions, never used in deployment.

    RARS_LAB=study_rars_routes bash scripts/run_rars_lab.sh routes1 4 routes \
        --panel bins1 --args population1 shells1 --source GC+NV+EBH+R:both
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor
from torch.nn import functional as F

import _rars_lab as lab
import _rars_probe as probe
from _rars_frame_write import coordinates, walsh
from _rars_value_write import _scale
from _rars_lab import View
from _rars_latin import encoding, soft
from _rars_law import separate
from _rars_population import context
from _rars_quota import prior
from _rars_routes import ARMS, intervene
from study_rars_omission import augment, fit


# ---- No query labels passed through the prediction interface
def _run(v: View, d: Tensor, moments: Tensor) -> tuple[dict, dict]:
    a, q = v.active, v.h[:, v.k:]
    reference = v.forward(), v.forward(d[None])
    with torch.autocast("cuda"):
        off = torch.cat((a, q), dim=1)
        on = torch.cat(((a.float() + d[None, :v.k]).to(a.dtype), (q.float() + d[None, v.k:]).to(q.dtype)), dim=1)

        def finish(x: Tensor) -> Tensor:
            return x[0, v.k:, :v.c].float() / v.temperature

        outputs, diagnostic = intervene(v.pred, off, on, v.k, moments, finish)
    for endpoint, exact in zip(("off", "on"), reference):
        if not torch.equal(outputs[endpoint], exact):
            raise ValueError(("Native endpoint mismatch", endpoint, (outputs[endpoint] - exact).abs().max()))
    return outputs, diagnostic


def displacement(v: View, y: Tensor, p: Tensor, m: Tensor, order: Tensor, frame: bool) -> Tensor:
    """Recover the exact unchanged frame or dictionary field on the common support."""
    if frame:
        h = v.h[0, :v.k].float()
        pi = F.one_hot(y, p.size(1)).float().mean(0)
        terms = coordinates(m, p, pi, order, "frame")
        basis = walsh(terms.size(1), h.size(1), h.device, 5119)
        return 2.**.5 * ((h.norm() / v.k**.5 / 8.) * (_scale(terms, p-pi, order) @ basis))
    common, contrast, *_ = separate(v, y, p, m, order)
    return .25 * (common + contrast)


def _predict(
    vs: list[View], z: Tensor, m: Tensor, order: Tensor, labels: Tensor, ids: Tensor,
    frame: bool, unified: bool = False,
) -> tuple[dict, dict]:
    moments = F.one_hot(labels[ids], z.size(1)).float()
    p = (z - prior(labels, ids, z.size(1))).softmax(1)
    logits, records = {}, []
    for v in vs:
        if unified:
            from _rars_rei_recipe import update
            from _rars_unified import class_field

            delta = update(v.h[0], class_field(m, p, labels[ids], order))
        else:
            delta = displacement(v, labels[ids], p, m, order, frame)
        offset = prior(v.y, ids, v.c)
        answers, diag = _run(v, delta, moments)
        records.append(diag)
        for name, value in answers.items():
            logits.setdefault(name, []).append(value + offset)
    out = {}
    for name, value in logits.items():
        out["only/" + name] = sum(scores[:, v.mapping] for v, scores in zip(vs, value))
        out["60/" + name] = soft(vs, value, z[len(ids):], .60)
    observed = {key: torch.stack([r[key] for r in records]).mean(0) for key in records[0] if key != "ids"}
    observed["ids"] = records[0]["ids"]
    return out, observed


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Keep complete original-class targets for the evaluation of attention mass, even for coded views."""
    source, = args.source
    u, y, order, *parts = context(data, args.args[0], idx)
    labels, ids = data["labels"], data["ids"]
    augment(data, idx, args.name, args.args[1], parts)
    unified = "unified" in args.args
    if unified:
        from _rars_rei_recipe import calibrate
        from _rars_prune import read
        from study_rars_joint_rei import ordered_views

        assert source == "GC+NV+EBH+R:sqrt"
        vs = ordered_views(vs, data, model, raw)
        design = read(*parts, source.split(":")[0], "both")
        score = calibrate(y, u, order, list(design))
        z, m = score.logits, score.parts
    else:
        if len(vs) > 1:
            vs = encoding(vs, data, model, raw, "sparse")
        z, m = fit(parts, source, y, u, order)
    out, record = _predict(vs, z, m, order, labels, ids, "frame" in args.args, unified)

    # Post-prediction diagnostics only. Each target gain uses the identical fixed fusion.
    actual = data["actual"]
    rows = record["ids"]
    query = rows[rows >= len(ids)] - len(ids)
    ones = F.one_hot(torch.cat([labels[ids], actual])[rows], z.size(1)).float()
    record["target"] = (record.pop("mass") * ones).sum(-1)
    record["initial"] = (record.pop("base_mass") * ones).sum(-1)
    nll = torch.stack([F.cross_entropy(out["60/" + a][query], actual[query], reduction="none") for a in ARMS])
    record["gain"] = nll[0:1] - nll
    torch.save({name: value.cpu() for name, value in record.items()}, lab.RUNS / args.name / f"{idx}.pt")
    return {f"{source}/{name}": value for name, value in out.items()}


if __name__ == "__main__":
    probe.STUDIES.update(routes="study_rars_routes")
    lab.main()
