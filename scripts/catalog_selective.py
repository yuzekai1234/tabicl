"""Audit classification benchmark coverage before examining any held-out scores.

Usage on A800-80G-8:
    python scripts/catalog_selective.py --out a53_catalog

This reads only benchmark metadata, split indices, and TALENT's *training*
label arrays. The provenance groups are deliberately conservative. Similar
names can indicate related tasks even if the exact row sets differ.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from pyarrow.parquet import read_schema

from _selective_splits import LONGDEV
from eval_clf import BENCH, TARGET


# ---- Name and provenance audit
ROOT = Path(BENCH)
RESULTS = Path("/data/yzk/tabicl/results/selective")
# Map source variants or related targets to a single family for sensitivity analyses.
# The strict comparison still uses every eligible table with its own official split.
FAMILIES = (
    ("Bank_Customer_Churn", "Bank_Customer_Churn_Dataset"),
    ("Marketing_Campaign", "Customer_Personality_Analysis"),
    ("Diabetes130US", "dabetes_130-us_hospitals"),
    ("GiveMeSomeCredit", "credit"),
    ("Fitness_Club", "Fitness_Club_c"),
    ("NATICUSdroid", "naticusdroid+android+permissions+dataset"),
    ("bank-marketing", "bank"),
    ("credit_card_clients_default", "default_of_credit_card_clients"),
    ("diabetes", "Pima_Indians_Diabetes_Database"),
    ("heloc", "FICO-HELOC-cleaned"),
    ("online_shoppers_intention", "online_shoppers"),
    ("qsar-biodeg", "QSAR_biodegradation", "qsar"),
    ("students_dropout_and_academic_success", "predict_students_dropout_and_academic_success"),
    ("taiwanese_bankruptcy_prediction", "company_bankruptcy_prediction"),
    ("kddcup09_appetency", "KDDCup09_upselling"),
    ("jungle_chess_2pcs_endgame_panther_lion", "jungle_chess_2pcs_raw_endgame_complete"),
    ("compas-two-years", "compass"),
    ("waveform-5000", "waveform_database_generator", "waveform_database_generator_version_1"),
    ("thyroid", "thyroid-ann", "thyroid-allbp", "allbp"),
    ("GAMETES_Epistasis", "GAMETES_Heterogeneity_20atts_1600_Het_0.4_0.2_50_EDM-2_001"),
    ("kr-vs-k", "kropt"),
    ("cmc", "contraceptive_method_choice"),
    ("ada", "ada_agnostic"),
    ("Water_Quality_and_Potability", "water_quality"),
)


def _key(name: str) -> str:
    return re.sub("[^a-z0-9]", "", name.lower())


def _family(name: str) -> str:
    if name.startswith("FOREX_"):
        return "forex"
    if name.startswith("BNG("):
        return "bng"
    for prefix in ("one-hundred-plants", "mfeat-"):
        if name.startswith(prefix):
            return _key(prefix)
    for cluster in FAMILIES:
        if _key(name) in {_key(x) for x in cluster}:
            return _key(cluster[0])
    return _key(name)


def _records() -> list[dict]:
    """Collect raw support sizes without reading evaluation labels or features."""
    result = []
    for r in pd.read_csv(ROOT / "splits/val_clf.csv").itertuples():
        n = int(round(r.n_samples * 2 / 3))
        result.append(dict(suite="val", dataset=r.name, openml=r.openml_did, features=r.n_features,
                           classes=r.n_targets, support=n, support_max=n, splits=2, query=r.n_samples - n))
    for r in pd.read_csv(ROOT / "splits/tabarena_clf.csv").itertuples():
        path = ROOT / f"tabarena/{r.did}_{r.name}_splits.json"
        folds = [s for s in json.loads(path.read_text())["splits"] if s["repeat"] == 0]
        n = [len(s["train"]) for s in folds]
        q = [len(s["test"]) for s in folds]
        names = read_schema(ROOT / f"tabarena/{r.did}_{r.name}.parquet").names
        width = sum(c != TARGET and not c.startswith("__index_level_") for c in names)
        result.append(dict(suite="tabarena", dataset=r.name, openml=r.did, features=width,
                           classes=r.NumberOfClasses, support=min(n), support_max=max(n),
                           splits=len(folds), query=min(q)))
    for r in pd.read_csv(ROOT / "splits/talent_clf.csv").itertuples():
        labels = np.load(ROOT / f"talent/data/{r.folder}/y_train.npy", allow_pickle=True).astype(str)
        if len(labels) != r.train:
            raise ValueError(f"Mismatch in training count: {r.folder}")
        classes = len(np.unique(labels))
        result.append(dict(suite="longdev" if r.folder in LONGDEV else "talent", dataset=r.folder,
                           openml=r.openml_did, features=r.n_features, classes=classes, support=len(labels),
                           support_max=len(labels), splits=1, query=r.val if r.folder in LONGDEV else r.test))
    return result


def _link(df: pd.DataFrame) -> pd.DataFrame:
    """Merge normalized names, related tasks and matching OpenML identifiers."""
    df = df.copy()
    df["family"] = df.dataset.map(_family)
    for _, group in df.dropna(subset=["openml"]).groupby("openml"):
        if group.family.nunique() > 1:
            chosen = min(group.family)
            df.loc[df.family.isin(group.family), "family"] = chosen
    df["suites"] = df.groupby("family").suite.transform(lambda s: "|".join(sorted(set(s))))
    df["dev_link"] = df.family.isin(df.loc[df.suite.isin(["val", "longdev"]), "family"])
    df["tabarena_link"] = df.family.isin(df.loc[df.suite == "tabarena", "family"])
    df["native_classes"] = df.classes.between(2, 10)
    df["long"] = df.native_classes & (df.support >= 16384)
    df["medium"] = df.native_classes & (df.support > 8192) & ~df.long
    df["strict_source"] = (~df.dev_link & ~df.dataset.str.startswith("BNG(")
                           & ((df.suite == "tabarena") | ((df.suite == "talent") & ~df.tabarena_link)))
    return df


# ---- Command line
def main() -> None:
    """Write a catalog and sample counts, with no performance metrics."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.out):
        p.error("Expected a fresh result name")
    df = _link(pd.DataFrame(_records()))
    if df.duplicated(["suite", "dataset"]).any():
        raise ValueError("Repeated dataset name within suite")
    target = RESULTS / args.out
    target.mkdir(exist_ok=False)
    df.to_csv(target / "tables.csv", index=False, mode="x")
    df.loc[df.long | df.medium].to_csv(target / "eligible.csv", index=False, mode="x")
    paths = [ROOT / f"splits/{s}_clf.csv" for s in ("val", "tabarena", "talent")]
    paths += [Path(__file__), Path(__file__).with_name("_selective_splits.py")]
    checks = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    with (target / "sha256.json").open("x") as fp:
        json.dump(checks, fp, indent=2)
    print(df.groupby("suite")[["native_classes", "medium", "long"]].sum())
    print("Strict families", df.loc[df.strict_source & df.long, "family"].nunique())


if __name__ == "__main__":
    main()
