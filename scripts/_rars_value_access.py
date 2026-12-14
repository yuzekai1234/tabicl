"""Post-selection read-volume ablation for study_rars_value.py.

Run with the access and ratios modes on A800. Each fraction uses the same two
receiver folds and nested subsets of the complement. No held-out receiver labels
can reach the fit of their own raw messages. Input to _one is physically sliced
to the permitted training rows, with all-row selection and code fitting shared.
"""

from __future__ import annotations

from dataclasses import asdict

import torch
from torch import Tensor

from _rars_value_fit import estimate
from _rars_value_read import Work, groups, measurements
from _rars_value_selection import select
from compare_selective_paper import SEEDS, bench
from study_rars_value import PATTERN, fingerprint, packed, phase, receiver_order, restricted


# ---- Draw nested row sets, never reselect A
def scopes(ids: Tensor, n: int, seed: int) -> dict[str, Tensor]:
    """Return exactly ceil(p*n) distinct, originally ordered rows, including all A."""
    if len(ids) != (n + 3) // 4 or not (ids[1:] > ids[:-1]).all():
        raise ValueError("A must be ordered and quarter-sized")
    mask = torch.ones(n, dtype=torch.bool, device=ids.device)
    mask[ids] = False
    rest = torch.where(mask)[0]
    gen = torch.Generator(device=ids.device).manual_seed(seed + 1217)
    perm = rest[torch.randperm(len(rest), device=ids.device, generator=gen)]
    result, prev = {}, ids
    for key, count in (("p25", len(ids)), ("p50", (n + 1) // 2), ("p100", n)):
        allowed = torch.cat((ids, perm[:count - len(ids)])).sort().values
        if not torch.equal(allowed[torch.searchsorted(allowed, prev)], prev):
            raise ValueError("Nested budget violation")
        result[key] = prev = allowed
    return result


def _measure(
    x: Tensor, y: Tensor, dest: Tensor, c: int, seed: int, work: Work,
) -> list[Tensor]:
    """A one-class or constant-feature reference has no possible tree split."""
    if torch.all(y == y[0]) or (x.amax(0) == x.amin(0)).all():
        a = measurements(x, y, dest, c, seed, "GNCERB", work)
        p = torch.bincount(y, minlength=c).float() / len(y)
        for name, smooth in (("T", .001), ("X", .002)):
            v = (p + smooth / c).log()
            a[name] = (v - v.mean())[None, :, None].expand(len(dest), -1, -1)
    else:
        a = measurements(x, y, dest, c, seed, PATTERN, work)
    return groups(a, "GNCERB", "TX")


def fold_indices(active: Tensor, order: Tensor, size: int) -> list[tuple[Tensor, Tensor, Tensor, Tensor]]:
    """Local fit, calibration, receiver and omitted positions for each receiver fold."""
    keep = torch.ones(size, dtype=torch.bool, device=active.device)
    keep[active] = False
    extra = torch.where(keep)[0]
    a, b = order.tensor_split(2)
    result = []
    for opposite, recv in ((a, b), (b, a)):
        first, cal = opposite.tensor_split(2)
        fit = torch.cat((active[first], extra)).sort().values
        index = torch.cat((fit, active[cal], active[recv])).sort().values
        if not torch.equal(index, torch.arange(size, device=index.device)) or min(len(fit), len(cal)) < 2:
            raise ValueError("A receiver leaked into fit/calibration or the split is infeasible")
        result.append((fit, cal, recv, extra))
    return result


def fold_response(
    x: Tensor,
    y: Tensor,
    query: Tensor,
    active: Tensor,
    split: tuple[Tensor, Tensor, Tensor, Tensor],
    c: int,
    seed: int,
    final: list[Tensor],
    bill: Work,
    costs: dict,
    no: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Calibrate on C. Only fit rows and C labels enter the estimated receiver field."""
    fit, cal, recv, extra = split
    k, q = len(active), len(query)
    with phase(costs, f"fit{no}"):
        dest = torch.cat((x[active[cal]], x[active[recv]], query))
        obs = _measure(x[fit], y[fit], dest, c, seed, bill)
    with restricted(len(y) * c >= 1_000_000), phase(costs, f"cal{no}"):
        a = [v[:len(cal)] for v in obs]
        b = [torch.cat((v[len(cal):], n)) for v, n in zip(obs, final)]
        omitted = torch.bincount(y[extra], minlength=c)
        seen = torch.bincount(y[fit], minlength=c) - omitted + torch.bincount(y[active[cal]], minlength=c)
        population = omitted + seen * (k / (k - len(recv)))
        score, parts = estimate(a, y[active[cal]], population, b)
    return score[:-q], parts[:-q], score[-q:]


def _one(
    x: Tensor, y: Tensor, query: Tensor, active: Tensor, order: Tensor, c: int, seed: int,
) -> dict:
    """Compute one complete estimation rule, parameterized only by the table it can read."""
    k, q = len(active), len(query)
    costs, bill = {}, Work()
    with phase(costs, "refit"):
        final = _measure(x, y, query, c, seed, bill)
    z, m = x.new_zeros(k + q, c), x.new_zeros(k + q, c, len(final))
    output = x.new_zeros(q, c)
    certificates = []
    for no, split in enumerate(fold_indices(active, order, len(y))):
        fit, cal, recv, _ = split
        s, terms, last = fold_response(x, y, query, active, split, c, seed, final, bill, costs, no)
        z[recv], m[recv] = s[:len(recv)], terms[:len(recv)]
        z[k:] += .5 * s[len(recv):]
        m[k:] += .5 * terms[len(recv):]
        output += .5 * last
        certificates.append(dict(fit=len(fit), cal=len(cal), recv=len(recv),
                                 partitions=fingerprint(fit, active[cal], active[recv])))
    if not torch.isfinite(output).all():
        raise ValueError("Nonfinite final refit")
    return dict(**packed(z, m), out=output.cpu(), limit=len(y), costs=costs, trees=asdict(bill), splits=certificates)


def read_scopes(x: Tensor, y: Tensor, query: Tensor, meta: dict) -> list[dict]:
    """Fit on restricted data only. All three variants share selected row identities and order."""
    rows = []
    for trial in SEEDS:
        seed = bench._seed(meta["dataset"], meta["split"], trial)
        choice = select(x, y, seed)
        ids = choice.ids
        order = receiver_order(ids, seed)
        record = dict(trial=trial, seed=seed, ids=ids.cpu(), order=order.cpu(), assigned=fingerprint(ids),
                      folds=fingerprint(order), swaps=int(choice.swaps), change=float(choice.discrepancy_change),
                      bins=int(choice.matrix))
        for tag, scope in scopes(ids, len(y), seed).items():
            positions = torch.searchsorted(scope, ids)
            if not torch.equal(scope[positions], ids):
                raise ValueError("Different active selection")
            item = _one(x[scope], y[scope], query, positions, order, meta["c"], seed)
            record[tag] = dict(scope=fingerprint(scope), **item)
            print("budget", meta["dataset"], meta["split"], trial, tag, len(scope), flush=True)
        rows.append(record)
    return rows
