"""Retain failures in the original coverage denominator. Report an independent extension on A800.

    python scripts/study_rars_openml_constant.py predict --extra openml_const
    python scripts/study_rars_openml_constant.py score --extra openml_const --out uj_transfer

Requires the original immutable inventory and the failed CatBoost job logs.
Only an all-one-label reference changes the measurement function. Never
repair a partially completed table by discarding draws or replacing seeds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import Tensor

import _rars_reg_data as reg
from _rars_reg_run import fingerprint
import _rars_value_read as reader
from audit_rars_openml import Source, sealed
import report_rars_openml as report
from study_rars_openml import CODE, _run, location
from study_rars_reg_bank import ROOT


EXPANDED = (*CODE, "study_rars_openml_constant.py")
ORIGINAL = reader._boost
REASON = "Target contains only one unique value"


# ---- The exception rule only sees the current supervised reference and requested query count
def _measure(
    x: Tensor, y: Tensor, query: Tensor, c: int, work: reader.Work, calls: list[int],
) -> Tensor:
    if len(y) == 0 or x.size(0) != len(y) or y.min() < 0 or y.max() >= c:
        raise ValueError("Invalid tree reference")
    only = bool((y == y[0]).all())
    calls.append(len(y) if only else 0)
    if not only:
        return ORIGINAL(x, y, query, c, work)
    p = np.zeros((len(query), c))
    p[:, int(y[0])] = 1.
    # The driver expects five requests. Count zero trees for each constant.
    work.boost.charge(0, len(x), len(query), 0)
    return reader._center(torch.as_tensor(np.log(p+.001/c), dtype=torch.float32, device=x.device))


def _groups(pred: Path, log: Path, sources: list[Source]) -> tuple[list, list, dict]:
    failed, done = [], []
    evidence = {}
    logs = {p.name: p.read_text() for p in log.glob("*.log")}
    for src in sources:
        status = [location(pred, src, j).is_file() for j in range(src.shots)]
        if all(status):
            done.append(src)
            continue
        if src.kind != "clf" or any(status):
            raise ValueError("Unanticipated missing splits")
        for j in range(src.shots):
            start = f"begin clf {src.did} {j}\n"
            records = [file for file, lines in logs.items() if start in lines and
                       REASON in lines.split(start, 1)[1].split("\nbegin ", 1)[0]]
            if not records:
                raise ValueError("Missing exception log")
            evidence[location(pred, src, j).name] = dict(reason=REASON, logs=sorted(records))
        failed.append(src)
    if len(evidence) != 2 or len(failed) != 1:
        raise ValueError("Unexpected coverage")
    return done, failed, evidence


def _account(data: dict, calls: list[int]) -> list[dict]:
    info = json.loads(str(data["meta"]))
    if len(calls) != 5*len(reg.SEEDS) or not sum(calls):
        raise ValueError("Missing requests or expected single-class exception")
    result = []
    for draw, five in zip(info["draws"], np.array(calls).reshape(-1, 5), strict=True):
        constant = int((five > 0).sum())
        if draw["work"]["boost"]["trees"] != 320*(5-constant):
            raise ValueError("Tree request accounting")
        result.append(dict(trial=draw["trial"], constants=constant, actual_fits=5-constant, references=five.tolist()))
    return result


def _extension(folder: Path, tasks: list, failures: dict) -> None:
    folder.mkdir(exist_ok=False)
    ledger = {}
    code = fingerprint(EXPANDED)
    for src in tasks:
        for i in range(src.shots):
            path = location(folder, src, i)
            calls = []

            def measure(x: Tensor, y: Tensor, q: Tensor, c: int, work: reader.Work) -> Tensor:
                return _measure(x, y, q, c, work, calls)

            with patch.object(reader, "_boost", measure):
                _run(src, i, code, path)
            hashes = reg.file_hash(path)
            events = _account(report._load(path, hashes), calls)
            ledger[path.name] = dict(sha=hashes, calls=calls, draws=events)
            print(path.name, [z["constants"] for z in events], flush=True)
    record = dict(code=code, records=ledger, failures=failures)
    (folder / "coverage.json").write_text(json.dumps(record, sort_keys=True, indent=2)+"\n")


# ---- Complete preflight of both independently versioned groups. Then read outcomes.
def _score(scan: Path, pred: Path, extra: Path, out: Path, groups: tuple) -> None:
    done, failed, evidence = groups
    catalog, items = sealed(scan)
    ledger = json.loads((extra / "coverage.json").read_text())
    if ledger["code"] != fingerprint(EXPANDED) or ledger["failures"] != evidence:
        raise ValueError("Extension changed")
    key_a = report._check_inventory(pred, done)
    key_b = report._check_inventory(extra, failed)
    report._verify(pred, done, key_a, fingerprint(CODE))
    report._verify(extra, failed, key_b, fingerprint(EXPANDED))
    fixes = []
    for src in failed:
        for i in range(src.shots):
            path = location(extra, src, i)
            line = ledger["records"][path.name]
            data = report._load(path, line["sha"])
            if _account(data, line["calls"]) != line["draws"]:
                raise ValueError("Wrong tree cost")
            fixes.extend(dict(kind=src.kind, did=src.did, split=i, **row) for row in line["draws"])
    print("sealed before scoring", len(key_a), len(key_b), flush=True)
    rows, receipts, work = [], [], []
    for src in items:
        folder, key = (pred, key_a) if src in done else (extra, key_b)
        for i in range(src.shots):
            path = location(folder, src, i)
            report._score(src, i, report._load(path, key[path.name]), receipts, rows, work)
    if report._check_inventory(pred, done) != key_a or report._check_inventory(extra, failed) != key_b:
        raise ValueError("Supplement changed during scoring")
    sealed(scan)
    labels = ["kind", "did", "split", "trial"]
    records = pd.DataFrame(fixes)
    external = pd.DataFrame(work).merge(records, how="left", on=labels, validate="one_to_one")
    external["boost_requests"] = external.boost_fits
    external["boost_fits"] = external.actual_fits.fillna(external.boost_fits)
    draws = pd.DataFrame(rows)
    tables = report._tables(draws, catalog)
    retired = {s.did for s in failed}
    tables["extension"] = (tables.kind.eq("clf") & tables.did.isin(retired)).astype(int)
    blocks, costs = [], []
    for name, group in (("original", tables[tables.extension == 0]), ("extended", tables)):
        a, b = report._summaries(group)
        blocks.append(a.assign(protocol=name))
        costs.append(b.assign(protocol=name))
    files = {"draws": draws, "tables": tables, "summary": pd.concat(blocks), "resources": pd.concat(costs),
             "external": external, "exceptions": records, "receipts": pd.DataFrame(receipts)}
    out.mkdir(exist_ok=False)
    for name, frame in files.items():
        frame.to_csv(out / (name+".csv"), index=False, lineterminator="\n", float_format="%.17g")
    manifest = dict(original_code=fingerprint(CODE), extension_code=ledger["code"], original=key_a, extended=key_b,
                    coverage=ledger, scan=reg.file_hash(scan / "sealed.json"), bootstrap=report.BOOT,
                    files={name: reg.file_hash(out / (name+".csv")) for name in files})
    (out / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2)+"\n")
    print("checked", len(tables), "tables", len(draws), "measurements", "unseen", draws.unseen.sum()/len(reg.SEEDS))


def main() -> None:
    """Require valid completion logs for the exact archived release."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["predict", "score"])
    parser.add_argument("--extra", required=True)
    parser.add_argument("--out")
    args = parser.parse_args()
    if not args.extra.isidentifier() or (args.action == "score" and not (args.out or "").isidentifier()):
        raise ValueError("Use named result directories")
    torch.set_num_threads(2)
    scan, pred, folder = ROOT / "uj_transfer_scan", ROOT / "openml_probe", ROOT / args.extra
    _, items = sealed(scan)
    groups = _groups(pred, ROOT.parents[1] / "logs/unified/uopm01", items)
    if args.action == "predict":
        _extension(folder, groups[1], groups[2])
    else:
        _score(scan, pred, folder, ROOT / args.out, groups)


if __name__ == "__main__":
    main()
