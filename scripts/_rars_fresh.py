"""Generate an independent support cache after a quota change, still entirely train-only.

    bash scripts/run_rars_lab.sh half1 8 fresh --source GNCELB --args 0.5 --panel panel01
    bash scripts/run_rars_lab.sh hbank1 8 bank --panel half1
"""

from __future__ import annotations

import argparse

import torch

from _rars_accum import _bins
from _rars_lab import RUNS, metrics, unpack, work
from _rars_quota import choose, prior
from _rars_spread import new_view
from _rars_thin import thin


# ---- A new matched group of internal comparisons
def assemble(args: argparse.Namespace, idx: int, data: dict, model, temp: float) -> dict:
    """Change the sampling distribution once and discard all superseded K-dependent tensors."""
    x, labels, seed = data["x"], data["labels"], data["meta"]["seed"]
    k = len(data["ids"])
    base = choose(labels, k, seed, float(args.args[0]))
    if len(args.args) > 1 and args.args[1] in ("product", "gradmean", "gradient", "emphasis"):
        from _rars_selection_study import exchange
        from _rars_sufficient import gradient, maps
        fields = maps(x, seed)
        if args.args[1] not in fields:
            fields.update(gradient(fields["both"], labels, data["meta"]["c"], seed))
        ids = exchange(fields[args.args[1]], labels, base, seed, 6)
        cost = -1
    elif len(args.args) > 1:
        from _rars_transport import match
        ids = match(x, labels, base, args.args[1], seed)
        cost = -1  # pilot only, never reuse a budget from a different sampler
    else:
        ids, cost = thin(x, labels, base, seed)
    target = torch.cat((x[ids], data["query"]))
    pieces = []
    raw, corrected, full = 0., 0., 0.
    for old, item in zip(unpack(data, model, temp), data["views"]):
        v = new_view(model, old, target, old.mapping, ids, labels)
        logits = v.forward()
        pieces.append(dict(item, hidden=v.h, active=v.active, raw=logits))
        raw += logits[:, v.mapping]
        corrected += (logits + prior(v.y, ids, v.c))[:, v.mapping]
        full += item["full"][:, v.mapping]
    meta = dict(data["meta"], assigned=work._hash(ids), cost=cost)
    current = dict(data, ids=ids, base=base, views=pieces, meta=meta)
    fields = _bins(current, args.source, "norm")
    torch.save(dict(current, **fields, key=meta["key"], assigned=meta["assigned"]), RUNS / args.name / f"{idx}.pt")
    scores = dict(raw=raw, corrected=corrected, full=full)
    for name, z in fields.items():
        scores[name] = z[k:]
        scores[name + "_late"] = .5*(z[k:] + corrected)
    return dict(**meta, scores=metrics(scores, current["actual"]))
