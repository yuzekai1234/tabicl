"""Profile the complete empirical readout on a train-only panel before choosing a recipe.

    RARS_LAB=audit_rars_likelihood bash scripts/run_rars_lab.sh ledger 4 audit --panel bins1 \
        --evidence bbank1 --args pilot1

The billing unit is one full batch of queries after a cold support construction.
This is an exploratory per-module estimator, not the locked benchmark result.
No alternative arms are added together. CatBoost/ExtraTrees routing is not a dense map.
"""

from __future__ import annotations

import json
import traceback
from contextlib import contextmanager
from typing import Iterator

import torch
from torch.nn import functional as F

from _rars_accum import _boxes
from _rars_channels import project
from _rars_counter2 import render
from _rars_density import _conditional, _one_dim, _radial
from _rars_joint import _local, Bill
from _rars_joint_fit import solve
from _rars_kernel import Field, axis
from _rars_lab import RUNS, frozen, parse, tickets, unpack
from _rars_map import support
from _rars_probe import inputs
from _rars_unpool import rescale, rotate
from _selective_shallow_flops import ReaderMeter
from compare_selective_paper import _bounded
from tabicl._model._anchor_discriminant import ClassMoments
from tabicl._model._anchor_exact import KeyMemory
from tabicl._model._anchor_fold import FoldGeometry
from tabicl._model._anchor_metric import SupportMap


# ---- Named cost blocks
@contextmanager
def phase(dest: dict, name: str) -> Iterator[None]:
    """Count dispatched contractions and account separately for higher order linalg."""
    meter = ReaderMeter()
    with meter.phase("metric"):
        yield
    events = meter.report()
    row = events["total"]
    for label, shape, _, _, copies in events["shapes"].get("metric", []):
        if "eigh" in label:
            row["eig_est"] = row.get("eig_est", 0) + 10*shape[-1]**3*copies
    dest[name] = row


def profile(data: dict, bank: dict, model, temp: float) -> dict:
    """Measure equivalent subexpressions once apiece. Exclude the unused final kernel mass."""
    costs = {}
    x, y, dst, c, _, _, order, labels, ids = support(data)
    seed, k = data["meta"]["seed"], len(ids)
    whole = torch.bincount(labels, minlength=c).tolist()
    parts = 0
    counts = torch.bincount(labels[ids], minlength=c).tolist()
    for n, active in zip(whole, counts):
        if n == active:
            continue
        blocks = (n + 4095)//4096
        for t in range(blocks):
            n0 = active//blocks + int(t < active%blocks)
            n0 += (n-active)//blocks + int(t < (n-active)%blocks)
            parts += 2*n0*n0*(128+1)
    costs["bins"] = dict(matmul=parts)
    costs["neural"] = dict(matmul=sum(v["neural"] for v in data["views"]))
    costs["full"] = dict(matmul=sum(v["reference"] for v in data["views"]))
    with phase(costs, "G"):
        moments = ClassMoments.fit(x, y, c)
        g = moments.read(dst)
    with phase(costs, "C"):
        white = _conditional(x, y, dst, moments)
    with phase(costs, "N"):
        cal = FoldGeometry.fit(x, y, c, seed, "none", 16, False).calibration
        scale = cal.memory.precision.float().clamp_min(1.e-8).sqrt()
        b = ((cal.mapping.apply(dst).float() - cal.memory.mean) / cal.memory.scale).clamp(-6., 6.)
        n0 = _radial(cal.memory.bank*scale, y, b*scale, c)
    with phase(costs, "E"):
        e = KeyMemory.fit(x, y, c).read(dst)
    with phase(costs, "L"):
        l = _one_dim(x, y, dst, c)
    with phase(costs, "B"):
        b = _boxes(x, y, dst, c)["B"]
    with phase(costs, "R"):
        mapping = SupportMap.fit(x, "hybrid")
        u, q = mapping.apply(x), mapping.apply(dst)
        m, s = u.mean(0), u.std(0).clamp_min(.001)
        a, t = [((v-m)/s).clamp(-4., 4.)/u.size(1)**.5 for v in (u, q)]
        use = torch.randperm(len(u), generator=torch.Generator(device=u.device).manual_seed(815),
                             device=u.device)[:3072]
        hot = F.one_hot(y[use], c).float()
        metric, terms = x.new_ones(u.size(1)), []
        for j in range(3):
            est = Field.fit(a[use], hot, metric)
            z = est.apply(t)
            terms.extend((z, (z.clamp_min(0)+.01/c).log(), 2.*torch.asinh(8.*(z-est.mean))))
            if j < 2:
                metric = axis(est.agop(a[use]), False, .25)
        r = torch.stack(terms, 2)
        r = r-r.mean(1, keepdim=True)
    with phase(costs, "calibrate"):
        direct = torch.cat((bank["u"][:k, :, :2], bank["full"][:, :, :2]))
        z, factors = solve([g, n0, white, e, l, b, r], labels[ids], torch.bincount(y, minlength=c), order,
                           direct, .5, 4., 0.)
    with phase(costs, "write"):
        for v in unpack(data, model, temp):
            target = v.mapping[labels[ids]]
            base = render(v, target, "center")
            m = project(v, factors, z.softmax(1))
            vec = rotate(m-m.mean(-1, keepdim=True), base, "walsh", 123)
            p = v.project(z.softmax(1))
            ref = (p-F.one_hot(target, v.c).float().mean(0)) @ base
            rescale(vec, ref, order)
            rescale(p.clamp_min(.0001).log() @ base, ref, order)
    with phase(costs, "old_local"):
        _local(x, y, dst[:k], c, Bill())
        _local(data["x"], labels, data["query"], c, Bill())
    return costs


# ---- Private score-free intermediates
@torch.no_grad()
def main() -> None:
    """Read train-only inputs in an isolated worker."""
    args = parse()
    torch.set_num_threads(2)
    model, temp = frozen()
    root = RUNS / args.name
    with _bounded(), (root / f"part_{args.worker}.jsonl").open("x") as fp:
        for i in tickets(root, args.limit or 238):
            try:
                print(i, flush=True)
                data = torch.load(RUNS / args.panel / f"{i}.pt", weights_only=True, map_location="cuda")
                bank = inputs(args, i, data)
                costs = profile(data, bank, model, temp)
                if args.args:
                    pilot = torch.load(RUNS / args.args[0] / f"{i}.pt", weights_only=True, map_location="cpu")
                    if pilot["key"] != data["meta"]["key"]:
                        raise ValueError("Inconsistent split")
                    for limit, pairs in pilot["checks"].items():
                        costs[f"check{limit}"] = dict(matmul=sum(t[2] for t in pairs))
                record = dict(id=i, **data["meta"], costs=costs)
            except Exception as exc:
                traceback.print_exc()
                record = dict(id=i, error=str(exc))
            fp.write(json.dumps(record, allow_nan=False)+"\n")
            fp.flush()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
