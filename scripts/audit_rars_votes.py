"""Test which inputs vary across repeated evaluations of a predeclared supplementary recipe.

    python scripts/audit_rars_votes.py 2

Needs the original forest and scores. This compares fitted inputs without
ever reading the evaluation labels in the decision or matching logic.
"""

from __future__ import annotations

import argparse
from functools import partial
import json
from unittest.mock import patch

import torch

import _rars_compact_score as study
from _rars_value_fixed import fixed_codes
from _rars_value_write import encoded
from compare_selective_paper import _bounded
from study_rars_compact import FOLDER, read_forest
from study_rars_value import fingerprint, load_split, manifest


# ---- Localize differences to raw class measurements
@torch.no_grad()
def diagnose(idx: int) -> None:
    """Compare upstream arrays, calibrated estimates and downstream predictions separately."""
    meta, old, y, classes, _ = load_split(idx, *manifest()[idx])
    source = json.loads((FOLDER / "scores" / f"{idx}.json").read_text())
    views = encoded(old, y, len(classes))
    bank = read_forest(meta, True)
    args = (0, 17, meta, views, y, bank)
    originals, runs = study.observe, []
    print(meta["dataset"], len(y), len(classes), flush=True)

    def run(ordered: bool) -> tuple[dict, dict, dict]:
        fields = {}

        def observe(*a) -> dict:
            data = originals(*a)
            for key, value in data.items():
                fields[a[-1], key] = fingerprint(value)
            return data

        with patch.object(study, "metric", partial(study.metric, ordered=ordered)), patch.object(study, "observe", observe):
            output, report = study.predict_all(*args)
        return fields, {k: report[k]["field"] for k in study.VARIANTS}, {k: fingerprint(v) for k, v in output.items()}

    for ordered in (False, False, True, True):
        runs.append(run(ordered))
    for i, j in ((0, 1), (0, 2), (2, 3)):
        changed = [[k for k in a if a[k] != b[k]] for a, b in zip(runs[i], runs[j])]
        print(i, j, changed[0], changed[1], "number of changed arms", len(changed[2]), flush=True)
    initial = source["rows"][0]
    print("vs archived", [k for k in study.VARIANTS if runs[-1][1][k] != initial[k]["field"]], flush=True)
    if runs[2] != runs[3]:
        raise RuntimeError("Fixed reduction failed")
    for i in (0, 1):
        if any(k[1] != "V" and digest != runs[2][0][k] for k, digest in runs[i][0].items()):
            raise ValueError("Difference outside the weighted neighborhood frequencies")


def main() -> None:
    """Run in a single process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("idx", type=int, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with _bounded(), fixed_codes(study):
        for i in args.idx:
            diagnose(i)


if __name__ == "__main__":
    main()
