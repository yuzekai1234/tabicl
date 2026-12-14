"""Reapply the sealed classification masks without changing a single prediction on A800.

    python scripts/audit_rars_spline_boundaries.py --out uj_spline_boundaries

Requires the complete paired study and the original feature-only boundary audit.
Claims about the primary recipe refer to audit_rars_unified_boundaries.py.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from typing import Iterator

import numpy as np
import pandas as pd
import torch

from _rars_reg_data import file_hash
from audit_rars_unified_boundaries import _class_values, _conditions, _match, _read_masks
from compare_selective_paper import SEEDS, bench, scale
from report_rars_spline_official import NAMES
from audit_rars_near_boundaries import _aggregate, _summary, _verify
from study_rars_joint import ARENA, TALENT
from study_rars_spline_official import OUT
from study_rars_reg_bank import ROOT
from study_rars_value import BASE, fingerprint, manifest


SEALED = ROOT / "uj_boundaries"
STUDY = ROOT / "uj_spline_official"
BRANCHES = ("baseline_late", "baseline", "late", "proposed", "output")
WEIGHTS = ("", "70", "80")
KEYS = {k: v for k, v in NAMES.items() if v in {b+w for b in BRANCHES for w in WEIGHTS}}


# ---- Retrieve sealed probabilities. Do not use labels to construct masks or arms
def _class_cases(masks: dict) -> Iterator[dict]:
    jobs = manifest()
    files = defaultdict(list)
    for idx, (task, _) in enumerate(jobs):
        files[task["suite"], task["dataset"]].append(idx)
    for task, j in jobs:
        if j:
            continue
        suite, name = task["suite"], task["dataset"]
        bench.BENCH = ARENA if suite == "tabarena" else str(TALENT.parent.parent)
        config = argparse.Namespace(suite=suite, train_cap=0, query_cap=0, tabarena_repeats=10)
        for i, data in zip(files[suite, name], scale._tables(config, task), strict=True):
            if i % 100 == 0:
                print("classification", i, flush=True)
            split, _, y, _, truth, tr, te = data
            original = json.loads((BASE / "original" / f"{i}.json").read_text())
            record = json.loads((OUT / f"{i}.json").read_text())
            key = scale._key(suite, name, split, tr, te)
            classes = np.unique(y)
            if (original["row_key"] != key or record["meta"]["row_key"] != key
                    or original["features"] != record["meta"]["features"] or not np.isin(truth, classes).all()
                    or tuple(r["trial"] for r in record["rows"]) != tuple(SEEDS)):
                raise ValueError(("Split mismatch", i))
            full = torch.load(BASE / "original" / f"{i}.pt", map_location="cpu", weights_only=True)
            novel = full["novel"].numpy()
            if novel.sum() != original["novel"] or novel.shape != (len(te),) or novel.dtype != bool:
                raise ValueError("Stale novelty record")
            base = masks.pop(("cls", suite, name, split))
            subsets = _conditions(**base, identity=suite == "tabarena", novel=novel)
            target = np.searchsorted(classes, truth)
            archive = OUT / f"{i}.pt"
            if file_hash(archive) != record["prediction"]:
                raise ValueError("Modified tensor archive")
            saved = torch.load(archive, weights_only=True, map_location="cpu")
            for draw, pack in zip(record["rows"], saved["items"], strict=True):
                logits = pack["logits"]
                if any(fingerprint(logits[a]) != draw["hashes"][a] for a in KEYS):
                    raise ValueError("Logit archive mismatch")
                pred = {v: logits[k].cuda().softmax(1).cpu().numpy() for k, v in KEYS.items()}
                pred["full"] = full["prob"].numpy()
                expected = {v: draw["metrics"][k] for k, v in KEYS.items()}
                expected["full"] = original["product"]
                for subset, mask in subsets.items():
                    fields = {}
                    if mask.any():
                        for arm, probabilities in pred.items():
                            vals = _class_values(target[mask], probabilities[mask], len(classes) == 2)
                            for k, v in vals.items():
                                if subset == "all":
                                    _match(v, expected[arm][k])
                                fields[f"{arm}_{k}"] = v
                    yield dict(protocol="classification", suite=suite, name=name, split=split, trial=draw["trial"],
                               c=len(classes), q=len(te), kept=int(mask.sum()), subset=subset, **fields)


# ---- Require complete draws even on masks with zero eligible queries
def main() -> None:
    """Publish a separate sensitivity analysis, leaving the original files read-only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if not args.out.isidentifier() or len(KEYS) != 15:
        raise ValueError("Invalid destination or configuration")
    upstream = json.loads((STUDY / "manifest.json").read_text())
    if (upstream["trials"], upstream["fits"], upstream["splits"]) != (4020, 20100, 1340):
        raise ValueError("Partial formal panel")
    masks = {k: v for k, v in _read_masks(SEALED).items() if k[0] == "cls"}
    draws = pd.DataFrame(list(_class_cases(masks)))
    if masks:
        raise ValueError("Some masks were not used")
    splits, tables = _aggregate(draws)
    previous = pd.read_csv(SEALED / "tables.csv")
    checks = _verify(tables, previous)
    paired = _summary(tables)
    out = ROOT / args.out
    out.mkdir(exist_ok=False)
    files = {}
    for name, df in (("draws", draws), ("splits", splits), ("tables", tables), ("paired", paired)):
        path = out / (name+".csv")
        df.to_csv(path, index=False, lineterminator="\n", float_format="%.17g")
        files[path.name] = file_hash(path)
    stamps = {"masks": file_hash(SEALED / "sealed.json"), "reference": file_hash(SEALED / "tables.csv"),
              "study": file_hash(STUDY / "manifest.json"), "checks": checks, "files": files}
    (out / "manifest.json").write_text(json.dumps(stamps, indent=2, sort_keys=True)+"\n")
    print("checked", checks, "paired", len(paired))


if __name__ == "__main__":
    main()
