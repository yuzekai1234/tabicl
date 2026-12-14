"""Measure cross-fitted heteroscedasticity behind a single-pass readout.

    bash scripts/run_rars_unified.sh rsig 4 1 1 study_rars_uncertainty.py --tag rsig --input rf01

    bash scripts/run_rars_unified.sh rpool1 4 1 1 study_rars_uncertainty.py --tag rpool1 --input rf01 --risk pooled

Development only. All error models refer solely to the support rows that
were excluded from their own calibration. There is no query-batch scaling.
The readout is used after inference, never an input into the support stream.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

import _rars_rei_recipe as recipe
from _rars_reg_data import inputs, outcomes, score
from _rars_reg_reader import Evidence
from study_rars_reg_bank import ROOT, atomic, recover, result_path, schedule
from study_rars_reg_routes import reference


# ---- Predict squared prediction error from the U-only measurements
def _pool(z: np.ndarray, e2: np.ndarray) -> np.ndarray:
    """Local second moment from a training quantile neighborhood, shrunk by its sampling noise."""
    k = len(e2)
    train, test = z[:k], z[k:]
    order = np.argsort(train, kind="stable")
    shape = int(np.ceil(np.sqrt(k)))
    size = min(k, max(16, shape))
    # Give identical predictions the same window, using the center of the tie group.
    ordered = train[order]
    left = np.searchsorted(ordered, test)
    right = np.searchsorted(ordered, test, side="right")
    begin = np.maximum(0, np.minimum(k-size, (left + right - size)//2))
    end = begin + size
    first, last = ordered[begin], ordered[end-1]
    begin = np.searchsorted(ordered, first)
    end = np.searchsorted(ordered, last, side="right")
    s = np.r_[0., np.cumsum(e2[order])]
    return (s[end]-s[begin] + 16.*e2.mean()) / (end-begin + 16.)


def _signals(
    target: np.ndarray, read: Evidence, basis: np.ndarray, coef: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    k = len(target)
    center = read.scores.cpu().numpy()
    error = center[:k] - target
    order = read.order.cpu().numpy()
    spread = np.zeros(len(center))
    for rows, w in zip((*np.array_split(order, 2), slice(k, None)), coef, strict=True):
        spread[rows] = np.sqrt(((basis[rows]-center[rows, None])**2) @ w)
    np.testing.assert_allclose(spread[k:], read.prior_disagreement, atol=1.e-9, rtol=1.e-7)
    terms = {
        "location": center,
        "spread": spread,
        "deviation": np.median(abs(basis-center[:, None]), axis=1),
        "majority": np.median(basis, axis=1),
        "range": np.quantile(basis, .75, axis=1) - np.quantile(basis, .25, axis=1),
    }
    return terms, error


def _scale(
    target: np.ndarray, read: Evidence, basis: np.ndarray, coef: np.ndarray,
) -> dict[str, np.ndarray]:
    terms, error = _signals(target, read, basis, coef)
    scales = {name: _pool(signal, error**2) for name, signal in terms.items()}
    scales["both"] = .5*(scales["location"] + scales["spread"])
    scales["all"] = np.mean(list(scales.values())[:5], axis=0)
    return scales


# ---- Identical reliability vectors for the matched write pair
def weights(
    width: np.ndarray, std: np.ndarray, read: Evidence, scales: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Compute every coefficient without using any query label or query-set moments."""
    k, risk, u = len(read.order), read.risk, read.disagreement
    eps = np.finfo(np.float64).eps * max(risk, 1.)
    s2 = np.maximum(width, eps)**2
    r2, spread = risk**2, u**2
    c = (1.+128./k)**2
    cap = 1. / (1.+spread/(4.*s2))
    out = {"locked": recipe.weight(width, read)}
    for name, risk2 in scales.items():
        def choose(local: np.ndarray, width2: np.ndarray, extra: np.ndarray) -> np.ndarray:
            return cap / (1. + (local + extra) / (width2*c))

        out[name] = choose(risk2, .5*(s2+risk2), spread)
        out[name+"_half"] = choose(.5*(risk2+r2), .5*(s2+r2), spread)
        out[name+"_joint"] = choose(risk2, .5*(s2+r2), spread)
        out[name+"_solo"] = choose(risk2, .5*(s2+risk2), 0.*spread)
    # Global references disentangle regularization of width and strength of disagreement.
    floor = .5*(s2+r2)
    for name, local in (("global", r2), ("spread", scales["spread"]), ("all", scales["all"])):
        for tag, top in (("soft", floor), ("views", s2+std**2)):
            adaptive = 1. / (1. + spread/(4.*top))
            out[name+"_"+tag] = adaptive / (1. + (local+spread)/(floor*c))
        base = cap / (1. + (local+spread)/(floor*c))
        out[name+"_sharp"] = cap / (1. + ((local+spread)/(floor*c))**1.5)
        out[name+"_clean"] = cap / (1. + local/(floor*c))
        out[name+"_smooth"] = .5*(out[name+"_sharp"]+base)
    return out


def main() -> None:
    """Reuse verified development endpoints. Do not expose a formal data option."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", required=True)
    p.add_argument("--risk", choices=("local", "pooled"), default="local")
    p.add_argument("--input", required=True, choices=("rf01", "rf02"))
    args = p.parse_args()
    assert args.tag.isidentifier()
    torch.set_num_threads(2)
    for task, trial in schedule(["internal"]):
        path = result_path(ROOT / args.tag, task, trial)
        path.parent.mkdir(exist_ok=True, parents=True)
        if path.exists():
            continue
        record = torch.load(result_path(ROOT / args.input, task, trial), map_location="cpu", weights_only=True)
        table, digest = inputs(task)
        ids, read, basis, coef = recover(table, digest, task, trial, "cpu")
        if digest != record["digest"] or record["trial"] != trial:
            raise ValueError("Different observations")
        old = reference(task, record["protocol"], trial, digest)
        np.testing.assert_array_equal(old.ids, ids)
        before, after = (tuple(t.numpy() for t in record["state"][key]) for key in ("off", "on"))
        arguments = table.y[ids], read, basis.numpy(), coef.numpy()
        values, info = {}, {"risk": read.risk}
        if args.risk == "pooled":
            import _rars_pooled_risk as pooled

            scales, strengths = pooled.risks(*_signals(*arguments))
            info.update(strengths)
        else:
            scales = _scale(*arguments)
        for driver, src in (("off", before), ("on", after)):
            rules = pooled.weights(src[1], read, scales) if args.risk == "pooled" else weights(*src[1:], read, scales)
            for branch, endpoint in (("late" if driver == "off" else "matched", before), (driver, after)):
                for name, alpha in rules.items():
                    if not np.all((alpha >= 0.) & (alpha <= 1.)):
                        raise ValueError(("Invalid mixture", name))
                    values[branch+"/"+name] = recipe.combine(endpoint[0], alpha, read)
                    info[driver+"_"+name] = alpha.mean().item()
                values[branch+"/off"] = recipe.combine(before[0], rules["locked"], read)
                values[branch+"/old"] = values[branch+"/locked"]
        y = outcomes(task)
        scores = {key: score(x, y) for key, x in values.items()}
        tag = "rf03" if args.input == "rf01" else "rf04"
        previous = torch.load(result_path(ROOT / tag, task, trial), map_location="cpu", weights_only=True)
        for mode in ("late", "off", "matched", "on"):
            if scores[mode+"/locked"] != previous["scores"][mode+"/unit_floor128"]:
                raise ValueError(("Changed baseline", mode))
        atomic(dict(scores=scores, suite=task.suite, dataset=task.name, trial=trial, n=len(table.y),
                    protocol=record["protocol"], mode=args.risk, diagnostics=info), path)
        print("done", task.name, trial, flush=True)


if __name__ == "__main__":
    main()
