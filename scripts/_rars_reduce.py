"""Which late components still matter once their shared probability is written into the context?

    bash scripts/run_rars_lab.sh cut1 8 reduce --panel half1 --evidence hbank1 --source GNCELB --args C E CE CD CL CA A

'J' stays the v2 reference in the corresponding quota group. No new tree fit
is needed in this internal ablation. Only components available in both fits count.
"""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import log_softmax
from torch import Tensor
from torch.nn import functional as F

from _rars_balance import signal
from _rars_lab import RUNS, View
from _rars_map import support
from _rars_probe import inputs
from _rars_quota import prior
from _rars_split import dictionaries


# ---- Calibrate only the supplied subset
def fit(
    z: np.ndarray, y: np.ndarray, dest: np.ndarray, pop: np.ndarray, init: np.ndarray, power: float = 1.
) -> np.ndarray:
    """Class-symmetric temperature shrinkage using population or alternative class costs."""
    n, c, p = z.shape
    target = np.bincount(y, minlength=c)
    freq = np.maximum(0., pop)
    mass = (freq**power/target.clip(1))[y]
    mass = mass / mass.mean()
    log = np.log(freq+.5)
    log -= np.log((freq+.5).sum())
    x = z - log[:, None]
    def objective(w: np.ndarray) -> tuple:
        score = log_softmax((x @ w) + power*log, axis=1)
        derivative = np.exp(score)
        derivative[np.arange(n), y] -= 1.
        value = -(score[np.arange(n), y] * mass).sum() + 2.*((w-init)**2).sum()
        grad = (derivative*mass[:, None]).ravel() @ x.reshape(-1, p)
        return value, grad + 4.*(w-init)
    opt = minimize(objective, init, jac=True, method="L-BFGS-B", bounds=[(0., 3.)]*p)
    return log + (dest-log[:, None]) @ opt.x


def choose(width: int, d: int, code: str) -> tuple:
    """Naming follows the two tree scores, distance, linear and kernel columns of the previous J."""
    pools = {"C": [0], "E": [1], "D": [2, 3], "L": [4, 5] if d <= 512 else [],
             "K": list(range(6 if d <= 512 else 4, width)), "A": list(range(2, width))}
    available = [i for letter in code for i in pools[letter] if i < width]
    if not available:
        raise ValueError("Empty readout")
    trees = int(0 in available) + int(1 in available)
    w = np.ones(len(available)) / len(available)
    if trees and len(available) > trees:
        w[:trees] = [.35, .25] if trees == 2 else [.6]
        w[trees:] = .4/(len(available)-trees)
    return available, w


def heads(bank: dict, data: dict, names: list[str]) -> dict:
    """Rebuild one aligned two-fold posterior from the stored, strictly U-only estimates."""
    _, _, _, c, _, _, order, labels, ids = support(data)
    k = len(ids)
    code = labels[ids].cpu().numpy()
    pop = torch.bincount(labels, minlength=c).cpu().numpy()
    counts = pop - np.bincount(code, minlength=c)
    design = bank["u"][:k].double().cpu().numpy()
    query = bank["full"].double().cpu().numpy()
    m = min(query.shape[2], design.shape[2])
    a, b = np.array_split(order.cpu().numpy(), 2)
    out = {}
    for name in names:
        idx, w = choose(m, data["x"].shape[1], name.rstrip("01"))
        power = .5 if name.endswith("1") else 0. if name.endswith("0") else 1.
        obs = np.ascontiguousarray(design[:, :, idx])
        q = np.ascontiguousarray(query[:, :, idx])
        z = np.empty((k+len(q), c))
        for tr, dest in ((a, b), (b, a)):
            train_pop = counts + np.bincount(code[tr], minlength=c)
            z[dest] = fit(obs[tr], code[tr], obs[dest], train_pop, w, power)
        z[k:] = fit(obs, code, q, pop, w, power)
        out[name] = torch.as_tensor(z, device=labels.device, dtype=torch.float32)
    return out


# ---- A single comparison harness across all removal choices
def transfer(v: View, y: Tensor, left: Tensor, right: Tensor, shift: Tensor) -> dict:
    """Consensus and disagreement in the case-control prior."""
    p, q = [v.project((z - shift).softmax(1)) for z in (left, right)]
    target = v.mapping[y]
    freq = F.one_hot(target, v.c).float().mean(0)
    base, extra = dictionaries(v, target)
    direction = extra["V"]
    direction = direction * (base.norm()/direction.norm().clamp_min(1.e-6))
    shared = ((p+q)*.5 - freq) @ base
    disagreement = (q-p) @ direction
    return {"mean": v.forward(.5*shared[None]), "pair": v.forward(.5*(shared+disagreement)[None])}


def score(vs: list[View], data: dict, raw: Tensor, z: Tensor, t: Tensor) -> dict:
    """Keep weights, logits and prior correction identical for each comparison."""
    ids, labels = data["ids"], data["labels"]
    k = len(ids)
    full_shift = prior(labels, ids, z.size(1))
    out = {"alone": t[k:]}
    pred = Counter()
    correction = 0.
    for v in vs:
        correction = correction + prior(v.y, ids, v.c)[v.mapping]
        for key, x in transfer(v, labels[ids], z, t, full_shift).items():
            pred[key] += x[:, v.mapping]
    blend = (z[k:] + t[k:])*.5
    for name, deep in {"off": raw, **pred}.items():
        adjusted = deep + correction
        out[f"only/{name}"] = adjusted
        out[f"half/{name}"] = adjusted.lerp(blend, .5)
        out[f"two/{name}"] = adjusted.lerp(blend, 2./3.)
        out[f"wide/{name}"] = adjusted.lerp(blend, .75 if len(vs)>1 else .5)
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Compare reduced evidence including calibrated single estimators."""
    bank = inputs(args, idx, data)
    if args.mode == "reduce":
        peers = heads(bank, data, args.args)
        peers["J"] = bank["joint"]
        torch.save(dict(**peers, key=data["meta"]["key"], assigned=data["meta"]["assigned"]),
                   RUNS / args.name / f"{idx}.pt")
    else:
        peers = {k: signal(k, args, idx, data, bank, vs[0]) for k in args.args}
    out = {}
    for source in args.source:
        z = signal(source, args, idx, data, bank, vs[0])
        for name, t in peers.items():
            pred = score(vs, data, raw, z, t)
            out.update({f"{source}/{name}/{label}": x for label, x in pred.items()})
    return out
