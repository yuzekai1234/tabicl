"""Controlled frozen feedforward and geometry probes. Internal classification only.

    RARS_LAB=study_rars_functional bash scripts/run_rars_lab.sh jacff1 4 functional \
        --panel bins1 --evidence bbank1 --args population1 shells1 response --source GC+NV+EBH+R:sqrt
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor

import _rars_lab as lab
import _rars_probe as probe
import _rars_rei_recipe as recipe
from _rars_cascade import propagate
from _rars_ffmap import candidates
from _rars_lab import View
from _rars_latin import soft
from _rars_population import context
from _rars_prune import read
from _rars_quota import prior
from study_rars_joint_rei import ordered_views
from study_rars_omission import augment


# ---- Direct interventions are diagnostics, separate from single-pass estimators
def _routes(
    v: View, d: Tensor, mode: str, scores: Tensor, order: Tensor, record: list[Tensor],
    moment: tuple[Tensor, Tensor] | None = None,
) -> dict[str, Tensor]:
    a, q = v.active, v.h[:, v.k:]

    def shifted(step: Tensor) -> Tensor:
        return torch.cat(((a.float() + step[None, :v.k]).to(a.dtype),
                          (q.float() + step[None, v.k:]).to(q.dtype)), dim=1)

    def finish(x: Tensor) -> Tensor:
        return x[0, v.k:, :v.c].float() / v.temperature

    with torch.autocast("cuda"):
        if mode in ("mirror", "midpoint"):
            if mode == "mirror":
                from _rars_mirror_attention import run
            else:
                from _rars_midpoint_bias import run

            if moment is None:
                raise ValueError("Missing moment coordinates")
            out, trace = run(v.pred, torch.cat((a, q), 1), shifted(d), *moment, finish)
            record.append(trace.cpu())
        elif mode == "transfer":
            from _rars_trace_gain import run

            out = run(v.pred, torch.cat((a, q), 1), shifted(d), v.h[0], d, order, finish)
        elif mode in ("similarity", "boost", "readable", "bilinear"):
            from _rars_similarity import run

            out, trace = run(
                v.pred, torch.cat((a, q), 1), shifted(d), shifted(-d), scores, v.h[0], v.k, finish, mode, order,
            )
            if trace is not None:
                record.append(trace.cpu())
        else:
            out = propagate(v.pred, torch.cat((a, q), 1), shifted(d), shifted(-d), v.k, finish, mode)
    for key, step in (("off", None), ("old", d[None]), ("neg", -d[None])):
        if key in out and not torch.equal(out[key], v.forward(step)):
            raise ValueError(("Native trajectory mismatch", key))
    return out


# ---- One ordered readout shared by all paired interventions
def study(args: argparse.Namespace, idx: int, data: dict, model: torch.nn.Module, vs: list[View], raw: Tensor) -> dict:
    """Compare with the locked method on internal queries. Return logits before accessing labels."""
    u, y, order, *parts = context(data, args.args[0], idx)
    labels, ids = data["labels"], data["ids"]
    vs = ordered_views(vs, data, model, raw)
    augment(data, idx, args.name, args.args[1], parts)
    source, = args.source
    if source != "GC+NV+EBH+R:sqrt":
        raise ValueError(source)
    design = list(read(*parts, source.split(":")[0], "both"))
    score = recipe.calibrate(y, u, order, list(design))
    field = recipe.categorical(labels, y, score, order)
    if args.args[2] == "covariance":
        from study_rars_covariance import get_class

        vote, variation = get_class(args.panel, idx, data["meta"], ids, parts[0]["T"][:, :, 1])
    if args.args[2] == "blocks":
        from _rars_block_injection import categorical as block_evidence
        from study_rars_block_reads import discrete

        repeated = discrete(args.panel, idx, data["meta"], ids)
        measured = block_evidence(labels, y, u, score, field, design, repeated["values"])
    if args.args[2] == "foldmatch":
        from _rars_matched_folds import categorical as fold_queries

        queries = fold_queries(labels, y, u, score, field, design)
    if args.args[2] in ("partial", "alignment"):
        from _rars_partial_reads import categorical as references

        target, refs = references(labels, y, u, score, field, design)
    moment = None
    if args.args[2] in ("mirror", "midpoint", "condition"):
        from _rars_mirror_attention import categorical as moments

        posterior = (score.logits - recipe.prior(labels, y, score.logits.size(1))).softmax(1)
        moment = moments(y, posterior)
    logits, record = {}, []
    for v in vs:
        shift = prior(v.y, ids, v.c)
        if args.args[2] in (
            "cascade", "parity", "similarity", "boost", "readable", "bilinear", "transfer", "mirror", "midpoint",
        ):
            d = recipe.update(v.h[0], field)
            endpoints = _routes(v, d, args.args[2], field.scores, field.order, record, moment)
            for name, value in endpoints.items():
                logits.setdefault(name, []).append(value + shift)
            continue
        logits.setdefault("off", []).append(v.forward()+shift)
        if args.args[2] == "covariance":
            from _rars_forest_covariance import candidates as covariance

            proposals = covariance(v.h[0], field, vote, variation, recipe.LAMBDA, record)
        elif args.args[2] == "blocks":
            from _rars_block_injection import candidates as block_updates

            proposals = block_updates(v.h[0], field, measured, recipe.LAMBDA, record)
        elif args.args[2] == "foldmatch":
            from _rars_matched_folds import candidates as matched

            proposals = matched(v.h[0], field, queries, recipe.LAMBDA, record)
        elif args.args[2] == "condition":
            from _rars_condition import candidates as condition

            if moment is None:
                raise ValueError("Missing condition anchors")
            proposals = condition(recipe.update(v.h[0], field), field.order, *moment, record)
        elif args.args[2] == "alignment":
            from _rars_alignment_gain import candidates as aligned

            proposals = aligned(v.h[0], field, target, refs, recipe.LAMBDA, record)
        elif args.args[2] == "partial":
            from _rars_partial_signal import candidates as partial_candidates

            proposals = partial_candidates(v.h[0], field, target, refs, recipe.LAMBDA)
        elif args.args[2] in ("secant", "source_metric"):
            adjusted = score.logits - recipe.prior(labels, y, score.logits.size(1))
            if args.args[2] == "secant":
                from _rars_secant_field import categorical

                proposals = categorical(v.h[0], field, adjusted, score.parts)
            else:
                from _rars_source_metric import categorical

                proposals = categorical(v.h[0], field, adjusted)
        else:
            proposals = candidates(v.pred, v.h[0], field, recipe.LAMBDA, args.args[2])
        for name, d in proposals:
            if not torch.isfinite(d).all():
                raise ValueError(("Invalid candidate", name))
            logits.setdefault(name, []).append(v.forward(d[None])+shift)
    if record:
        torch.save(torch.stack(record), lab.RUNS / args.name / f"{idx}.pt")
    out = {}
    for arm, terms in logits.items():
        if len(terms) != len(vs):
            raise ValueError("Missing view")
        out[f"{source}/only/{arm}"] = sum(s[:, v.mapping] for v, s in zip(vs, terms, strict=True))
        out[f"{source}/60/{arm}"] = soft(vs, terms, score.logits[len(ids):], recipe.CLASS_WEIGHT)
    return out


if __name__ == "__main__":
    probe.STUDIES.update(functional="study_rars_functional")
    lab.main()
