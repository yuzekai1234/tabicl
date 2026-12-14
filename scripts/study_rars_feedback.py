"""Use the fixed development-only width archives to test feedback robustness.

    bash scripts/run_rars_unified.sh rf03 4 1 1 study_rars_feedback.py --tag rf03 --input rf01

The loader refuses non-development tasks and unrecognized sources. Predicted
widths exist before any outcome is used. Every variant has both fixed donors.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from _rars_reg_data import inputs, outcomes, score
from _rars_reg_reader import Evidence, fuse
from study_rars_reg_bank import ROOT, atomic, recover, result_path, schedule
from study_rars_reg_routes import reference


# ---- Reliability transfer with a bounded influence of the decoder
def weights(mu: np.ndarray, width: np.ndarray, std: np.ndarray, read: Evidence) -> dict[str, np.ndarray]:
    """Evaluate one vector of per-query mixing weights with fixed training information."""
    k, risk, u = len(read.order), read.risk, read.disagreement
    eps = np.finfo(np.float64).eps * max(risk, 1.)
    sd = np.maximum(eps, width)
    prior = read.scores[k:].cpu().numpy()
    change = np.abs(prior - read.refit)
    disagreement = np.maximum(0., change - u)
    out = {"original": fuse(mu, width, read)[1]}
    for h in (64, 128):
        v = sd * (1. + h / k)
        cap = 1. / (1. + (u/(2.*sd))**2)
        ratio = (risk / v)**2 + (u / v)**2
        denom = v**2 + risk**2 + u**2
        delta = (mu-read.refit)**2
        base = cap / (1. + ratio)
        raw = {
            "base": base,
            "view": cap / (1.+ (risk**2+u**2)/(v**2+std**2)),
            "move": cap / (1.+ ratio + (disagreement / v)**2),
            "prior": cap / (1.+ ratio + (change / v)**2),
            "trust": cap / (1.+ ratio - .5*(u/v)**2),
            "smooth": cap / (1. + np.sqrt(ratio)),
            "inflated": cap / (1. + ratio / (1. + 1./(1.+(k/512.)**.5))),
        }
        for name, level in (("half", .5), ("unit", 1.)):
            # Stabilize the scale using the independent evidence error, never any query averages.
            adj = np.sqrt((sd**2+level*risk**2)/(1.+level))
            mixed = adj*(1.+h/k)
            alt = 1. / (1. + (u/(2.*adj))**2)
            raw[name+"_floor"] = cap / (1.+ (risk**2+u**2)/mixed**2)
            raw[name+"_all"] = alt / (1.+ (risk**2+u**2)/mixed**2)
            raw[name+"_guard"] = alt / (1.+ ratio)
            raw[name+"_mild"] = cap / (1.+ ratio * (ratio+.25)**(-.25*level))
            raw[name+"_partial"] = cap / (1.+ ratio / (1. + level * delta / denom))
            raw[name+"_scale"] = cap / (1.+ ratio / (1. + level))
            raw[name+"_conflict"] = base / (1. + level * (change / np.sqrt(denom))**2)
            raw[name+"_hedge"] = np.minimum(cap, (1. - level/2.) * base + (level/2.)*.5*cap)
        for key, weight in raw.items():
            if not np.all((weight >= 0.) & (weight <= 1.)):
                raise ValueError("Invalid mixture")
            out[key+str(h)] = weight
    return out


def main() -> None:
    """Use only previously generated development predictions, with exact replay checks."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", required=True)
    p.add_argument("--input", required=True, choices=("rf01", "rf02"))
    args = p.parse_args()
    assert args.tag.isidentifier()
    for task, trial in schedule(["internal"]):
        path = result_path(ROOT / args.tag, task, trial)
        path.parent.mkdir(exist_ok=True, parents=True)
        if path.exists():
            continue
        record = torch.load(result_path(ROOT / args.input, task, trial), map_location="cpu", weights_only=True)
        table, digest = inputs(task)
        idx, read, _, _ = recover(table, digest, task, trial, "cpu")
        assert digest == record["digest"] and record["trial"] == trial
        old = reference(task, record["protocol"], trial, digest)
        assert np.array_equal(old.ids, idx)
        before, after = (tuple(t.numpy() for t in record["state"][key]) for key in ("off", "on"))
        values = {}
        for p, src in (("off", before), ("on", after)):
            vector = weights(*src, read)
            for target, endpoint in (("late" if p == "off" else "matched", before), (p, after)):
                for tag, alpha in vector.items():
                    values[target+"/"+tag] = endpoint[0] + alpha * (read.refit - endpoint[0])
                values[target+"/off"] = old.means["late_only"]
                values[target+"/old"] = old.means["ours"]
        y = outcomes(task)
        scores = {key: score(x, y) for key, x in values.items()}
        for name in ("on", "off", "late", "matched"):
            assert scores[name+"/original"] == record["scores"][name+"/base"]
            assert np.isclose(scores[name+"/base128"]["rmse"], record["scores"][name+"/twice"]["rmse"],
                              atol=1.e-12, rtol=1.e-12)
        atomic(dict(scores=scores, suite=task.suite, dataset=task.name, trial=trial, n=len(table.y),
                    protocol=record["protocol"], mode="feedback"), path)


if __name__ == "__main__":
    main()
