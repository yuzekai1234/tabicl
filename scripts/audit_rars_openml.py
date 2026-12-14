"""Seal the supplementary OpenML transfer inventory before making predictions.

    python scripts/audit_rars_openml.py --out uj_transfer_scan

Compare only names, OpenML IDs and features. No query targets are used by
this audit. Private row fingerprints are not written to disk.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import pandas as pd
import torch

import _rars_reg_data as reg
from audit_rars_boundaries import signatures
from audit_rars_unified_boundaries import MODES, _frames
from study_rars_reg_bank import ROOT
from study_rars_value import manifest


@dataclass(frozen=True)
class Source:
    """One original validation table, before any split."""

    kind: str
    name: str
    did: int
    rows: int
    d: int
    classes: int

    @property
    def path(self) -> Path:
        """Return the sole original Parquet for this OpenML task."""
        path, = (reg.BENCH / f"val_tabpfn_{self.kind}").glob(f"{self.did}_*.parquet")
        return path

    @property
    def shots(self) -> int:
        """Use the original number of independent splits for this project panel."""
        return 2 if self.kind == "clf" else 1

    @property
    def reg_task(self) -> reg.Task:
        """Use the original random split, excluding every regression development ID."""
        if self.kind != "reg" or self.did in reg.DEV_IDS:
            raise ValueError("Not a supplementary regression task")
        return reg.Task("dev", self.name, "dev", self.rows, self.did)


# ---- Determine the entire inventory from the release, without outcomes
def inventory() -> list[Source]:
    """Return all 55 classification and the remaining 17 regression problems."""
    items = []
    for kind in ("clf", "reg"):
        catalog = pd.read_csv(reg.BENCH / "splits" / f"val_{kind}.csv")
        if catalog.openml_did.nunique() != len(catalog) or catalog.name.nunique() != len(catalog):
            raise ValueError("Duplicate table")
        if kind == "reg":
            if not set(reg.DEV_IDS).issubset(set(catalog.openml_did)):
                raise ValueError("Incomplete existing development panel")
            catalog = catalog[~catalog.openml_did.isin(reg.DEV_IDS)]
        if len(catalog) != (55 if kind == "clf" else 17):
            raise ValueError("Unexpected inventory")
        for row in catalog.itertuples():
            n = int(row.n_targets) if kind == "clf" else 0
            items.append(Source(kind, str(row.name), int(row.openml_did), int(row.n_samples), int(row.n_features), n))
    return items


def _normalize(name: str) -> str:
    return "".join(v for v in name.casefold() if v.isalnum())


def _previous() -> dict:
    ids = {}
    for task, _ in manifest():
        if task["suite"] == "tabarena":
            ids["cls", "tabarena", task["dataset"]] = int(task["openml"])
    for suite in ("tabarena", "dev"):
        for task in reg.tasks(suite):
            ids["reg", suite, task.name] = task.did
    if len(ids) != 38+13+36:
        raise ValueError("Unexpected OpenML identifiers")
    return ids


def _features(source: Source) -> pd.DataFrame:
    frame = pd.read_parquet(source.path)
    frame.pop(reg.TARGET)
    if not len(frame.columns) or len(frame) != source.rows:
        raise ValueError("Feature shape changed")
    return frame


def _collisions(sources: list[Source], mode: str, prior: dict) -> tuple[dict, list[dict]]:
    keys, counts, pairs = {}, {}, []
    for item in sources:
        keys[item] = signatures(_features(item), mode == "loose")
        counts[item] = dict(hits=set(), name=False, identity=False)
    total = 0
    for frame in _frames(mode):
        total += 1
        if total % 40 == 0:
            print(mode, total, flush=True)
        known = prior.get((frame.kind, frame.suite, frame.name))
        values = set(frame.rows)
        for item, (schema, rows) in keys.items():
            same = _normalize(item.name) == _normalize(frame.name)
            identifier = item.did == known
            hits = {j for j, v in enumerate(rows) if v in values} if schema == frame.schema else set()
            if hits or same or identifier:
                record = counts[item]
                record["hits"].update(hits)
                record["name"] |= same
                record["identity"] |= identifier
                pairs.append(dict(kind=item.kind, name=item.name, did=item.did, mode=mode, ref_kind=frame.kind,
                                  ref_name=frame.name, ref_suite=frame.suite, ref_did=known, name_match=int(same),
                                  id_match=int(identifier), feature_hits=len(hits)))
    if total != 437:
        raise ValueError("Missing reference feature tables")
    return counts, pairs


def _subsets(known: bool, strict: int, loose: int) -> tuple[bool, bool]:
    clean = not known and not strict
    return clean, clean and not loose


def scan(out: Path) -> None:
    """Save aggregate match counts with immutable input and code receipts."""
    items = inventory()
    prior = _previous()
    matches, pairs = {}, []
    for mode in MODES:
        matched, observations = _collisions(items, mode, prior)
        matches[mode] = matched
        pairs.extend(observations)
    records = []
    for item in items:
        strict, loose = matches["strict"][item], matches["loose"][item]
        if (strict["name"], strict["identity"]) != (loose["name"], loose["identity"]):
            raise ValueError("Name match changed")
        n, m = len(strict["hits"]), len(loose["hits"])
        clean, narrow = _subsets(strict["name"] or strict["identity"], n, m)
        records.append(dict(**asdict(item), splits=item.shots, strict=n, loose=m, name_match=int(strict["name"]),
                            id_match=int(strict["identity"]), strict_set=int(clean), loose_set=int(narrow),
                            source_sha=reg.file_hash(item.path)))
    out.mkdir(parents=True, exist_ok=False)
    table = pd.DataFrame(records)
    table.to_csv(out / "inventory.csv", index=False)
    pd.DataFrame(pairs).to_csv(out / "matches.csv", index=False)
    hashes = {name: reg.file_hash(out / name) for name in ("inventory.csv", "matches.csv")}
    (out / "sealed.json").write_text(json.dumps(hashes, sort_keys=True, indent=2)+"\n")
    print(table.groupby("kind")[["splits", "strict_set", "loose_set"]].sum())


def sealed(out: Path) -> tuple[pd.DataFrame, list[Source]]:
    """Reject changed sources or a subset selected after the audit."""
    seal = json.loads((out / "sealed.json").read_text())
    if set(seal) != {"inventory.csv", "matches.csv"}:
        raise ValueError("Scan not sealed")
    for name, digest in seal.items():
        if reg.file_hash(out / name) != digest:
            raise ValueError("Invalid scan digest")
    table = pd.read_csv(out / "inventory.csv")
    items = inventory()
    for item, row in zip(items, table.to_dict("records"), strict=True):
        if any(row[k] != v for k, v in asdict(item).items()) or reg.file_hash(item.path) != row["source_sha"]:
            raise ValueError("Supplementary data or inventory changed")
        if _subsets(row["id_match"] or row["name_match"], row["strict"], row["loose"]) != (
                row["strict_set"], row["loose_set"]):
            raise ValueError("Eligibility changed")
    return table, items


def main() -> None:
    """Run before starting the separate A800 inference workers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if not args.out.isidentifier():
        raise ValueError("Invalid output folder")
    torch.set_num_threads(2)
    scan(ROOT / args.out)
    sealed(ROOT / args.out)


if __name__ == "__main__":
    main()
