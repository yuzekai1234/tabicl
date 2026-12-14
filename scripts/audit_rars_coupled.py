"""Profile two-population conditional readout on a training-only panel on A800.

    RARS_LAB=audit_rars_coupled bash scripts/run_rars_lab.sh ledger2 8 ledger \
        --panel bins1 --source GNCERB --args population1

Tree routing is excluded from dense contractions. For this conservative
development estimate, include unused helper operations (notably the extra
kernel-mass calculation). The release driver measures its own path.
"""

from __future__ import annotations

import json
import traceback

import torch

from _rars_lab import RUNS, frozen, large_fit, parse, tickets, unpack
from _rars_law import separate
from _rars_population import context, select
from _rars_quota import prior
from _rars_rotate_read import observations
from _rars_value_fit import calibrate
from _rars_value_selection import select as choose
from _rars_map import support
from audit_rars_likelihood import phase
from compare_selective_paper import _bounded


# ---- One cold query block per draw
def profile(data: dict, pattern: str, run: str, idx: int, model, temp: float) -> dict:
    """Measure active, cross-fit and full reads and prevent reuse across different real IDs."""
    costs = {}
    x, u, q, c, _, _, order, labels, ids = support(data)
    seed, k = data["meta"]["seed"], len(ids)
    fields = dict(seed=seed, c=c, keys=set(pattern))
    choice = choose(data["x"], labels, seed)
    if not torch.equal(ids, choice.ids):
        raise ValueError("MMD selection differs from its bank")
    costs["bins"] = {"matmul": int(choice.matrix)}
    costs["neural"] = {"matmul": sum(v["neural"] for v in data["views"])}
    costs["full"] = {"matmul": sum(v["reference"] for v in data["views"])}
    with phase(costs, "active"):
        observations(x, u, q, **fields)
    with phase(costs, "whole"):
        observations(data["x"].float(), labels, q[k:], **fields)
    gen = torch.Generator(device=x.device).manual_seed(seed+707)
    splits = torch.randperm(len(u), generator=gen, device=x.device).tensor_split(3)
    with phase(costs, "extra"):
        for i, recv in enumerate(splits):
            tr = torch.cat([v for j, v in enumerate(splits) if j != i])
            observations(x[tr], u[tr], x[recv], **fields)
    _, y, _, a, b, n = context(data, run, idx)
    measured = select(a, b, n, pattern, "both")
    with phase(costs, "calibrate"):
        pair = calibrate(y, u, order, *measured)
        read = pair.combine()
    with phase(costs, "write"):
        p = (read.logits-prior(labels, ids, c)).softmax(1)
        for v in unpack(data, model, temp):
            separate(v, y, p, read.parts, order)
    return costs


@torch.no_grad()
def main() -> None:
    """Generate one private cost ledger per dataset with no test feedback."""
    args = parse()
    torch.set_num_threads(2)
    model, temp = frozen()
    root = RUNS / args.name
    with _bounded(), (root / f"part_{args.worker}.jsonl").open("x") as fp:
        for i in tickets(root, args.limit or 238):
            try:
                print(i, flush=True)
                data = torch.load(RUNS / args.panel / f"{i}.pt", weights_only=True, map_location="cuda")
                with large_fit(data["meta"]):
                    costs = profile(data, args.source[0], args.args[0], i, model, temp)
                row = dict(id=i, **data["meta"], costs=costs)
            except Exception as exc:
                traceback.print_exc()
                row = dict(id=i, error=str(exc))
            fp.write(json.dumps(row, allow_nan=False)+"\n")
            fp.flush()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
