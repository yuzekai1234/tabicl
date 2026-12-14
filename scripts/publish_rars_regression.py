"""Build the offline paper tables and figures from verified RARS regression results.

    python scripts/publish_rars_regression.py --dest reg_release_01
    python scripts/publish_rars_regression.py --from-release reg_release_01 --dest reg_rebuild_01

Use --help for alternate run names. All names resolve under RARS_RESULTS.
This step does not touch query labels, weights or prediction archives.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import pandas as pd

from _rars_reg_data import file_hash
from _rars_reg_figures import contrasts, frontier
from _rars_reg_review import REPORT_FILES, Report, check, compare_reports, review, verified
from _rars_reg_run import experiment
from _rars_reg_tables import (
    access_contrasts, access_table, blend_bounds, budget_table, control_table, cost_table, main_table, mechanism_table,
    metric_rows, reader_contrasts, reader_table, screened_summaries, seed_tables, stage_table, unseen_table,
    view_tradeoffs,
)
from analyze_rars_regression import validate_loss_report
from check_rars_reg_precision import CUTOFF, validate_trace
from report_rars_regression import PRIMARY


# ---- Validate every source, including the pre-score inventory and post-hoc masks
SCRIPTS = Path(__file__).resolve().parent
TEMPLATE = SCRIPTS / "_rars_reg_card.html"
RUNS = {
    "main": "paper_v2", "eighth": "eighth_v2", "half": "half_v2", "uniform": "uniform_v2",
    "read25": "read25_v2", "read50": "read50_v2", "read100": "read100_v2",
    "no_tree": "no_tree_v2", "blocks": "blocks_v2", "check": "check_v2", "dev": "dev_lock1",
}
PROTOCOLS = ["single", "paper"]
FINGERPRINTS = {
    "reference": "2344b36c5a35b92b234f0914d57a34b9a64c9e7340e1d4f2ef276ffb8fa79b40",
    "main": "ac3f56f05658b2547f68134d9d4ae3d00664ff765a77d406dc79ebe9cf035479",
    "budget": "fcec5b996aee90a088a77ac1eba04d8b1fe1ef246f5e82f71f5e6cfe630b3506",
    "access": "b3e02ac162d480628ac84494bcbc239e2fbd7d0f568795cf23286d2d3a58d41d",
    "reader": "1131084abb3086ef70ea53f89b923f4a7b8f988c3701364d091dbc60cd35e18a",
}
ARTIFACTS = {
    "blind": ("files",),
    "audit": ("by_table", "splits", "sources"),
    "unseen": ("tables", "summary", "paired"),
    "replay": ("replay",),
    "native": ("native",),
    "overlap": ("inventory", "matches"),
    "diagnostics": ("losses",),
    "precision": ("precision",),
}


def _inputs(runs: dict[str, str], *, root: Path | None = None) -> dict[str, Report]:
    check(len(set(runs.values())) == len(RUNS), "One independent directory per study")
    reports = {key: review(name, root=root) for key, name in runs.items()}
    main = reports["main"]
    for key, report in reports.items():
        meta, cfg = report.manifest, report.config
        trials = "main"
        if key in ("eighth", "uniform", "half"):
            trials = "budget"
        elif key in ("no_tree", "blocks"):
            trials = "reader"
            check(cfg["reader"] == key and meta["matched"] == main.digest, "Unmatched reader")
        elif key in ("read25", "read50", "read100"):
            trials = "access"
            check(cfg["access"] == int(key[4:]) and meta["matched"] == main.digest, "Invalid access control")
        check(meta["code"]["reference"] == FINGERPRINTS["reference"], "Wrong reference revision")
        check(meta["code"]["trials"] == FINGERPRINTS[trials], "Wrong prediction revision")
        check(meta["backbone"] == main.manifest["backbone"], "Changed model revision")
        check(meta["environment"] == main.manifest["environment"], "Inconsistent runtime")
        check(cfg["denominator"] == {"eighth": 8, "half": 2}.get(key, 4), "Unexpected budget")
        check(cfg["selection"] == ("uniform" if key == "uniform" else "strata"), "Wrong draw")
        check(cfg["gain"] == .5 and cfg["risk_scale"] == .025, "Changed intervention")
        expected = PROTOCOLS if key in ("main", "blocks", "check") or trials == "access" else ["single"]
        check(meta["protocols"] == expected, "Wrong protocols")
        suites = {"dev": {"tune", "dev"}, "check": {"check"}}.get(key, {"tabarena", "talent"})
        check(set(report.tables.suite) == suites, "Wrong suites")
        if key not in ("main", "dev", "check"):
            compare_reports(main, report, matched=trials in ("access", "reader"))
    check(main.manifest["out"] == main.manifest["reference"], "Invalid primary reference")
    return reports


def _audits(main: Report) -> dict[str, dict[str, pd.DataFrame]]:
    root = main.folder.parent
    checked = {name: verified(root / name, keys) for name, keys in ARTIFACTS.items()}
    blind, audit, unseen, replay, native, overlap, diagnostics, precision = (checked[name][0] for name in ARTIFACTS)
    check(diagnostics["source"] == main.digest, "Different source for query losses")
    check(diagnostics["auditor"] == file_hash(SCRIPTS / "analyze_rars_regression.py"), "Wrong loss analysis")
    validate_loss_report(checked["diagnostics"][1]["losses"], main)
    check(overlap["audit"] == file_hash(root / "audit/manifest.json"), "Different input inventory")
    check(overlap["validation"] == 86 and overlap["official"] == 113, "Missing feature comparisons")
    check(len(checked["overlap"][1]["inventory"]) == 199, "Wrong overlap table count")
    check(blind["check_only"] and blind["files"] == 3920, "Incomplete pre-score inventory")
    check(blind["artifacts"]["files.csv"] == main.manifest["artifacts"]["files.csv"], "Blind manifest mismatch")
    check(audit["splits"] == 490 and audit["tables"] == 113, "Incomplete input inventory")
    check(unseen["source"] == main.digest and unseen["auditor"] == audit["auditor"], "Unrelated unseen data")
    check(not unseen["excluded"] and len(checked["unseen"][1]["tables"]) == 226 * 4, "Incomplete fresh scores")
    check(replay["inventory"] == file_hash(root / "blind/manifest.json"), "Replay from a different experiment")
    check(native["inventory"] == replay["inventory"] and native["verifier"] == replay["verifier"],
          "Different source or inventory for native check")
    direct = checked["native"][1]["native"]
    check(precision["source"] == main.digest and precision["cutoff"] == CUTOFF, "Unrelated precision study")
    check(precision["native"] == file_hash(root / "native/manifest.json"), "Unrelated native runs")
    check(precision["auditor"] == file_hash(SCRIPTS / "check_rars_reg_precision.py"), "Different precision check")
    validate_trace(checked["precision"][1]["precision"], direct, main)
    dimensions = ["suite", "name", "split", "protocol", "method", "trial"]
    keys = ["k", "q", "views"]
    primary = main.scores.loc[main.scores.split.isin(["test", "r0f0"]) &
                              main.scores.method.isin(["full", "subset"]) &
                              main.scores.trial.isin(["reference", "17"])]
    lhs = direct.set_index(dimensions)[keys].sort_index()
    rhs = primary.set_index(dimensions)[keys].sort_index()
    check(len(lhs) == 452 and lhs.equals(rhs), "Incomplete native check")
    scale = direct[["train_sd", "max_abs", "scaled_rms", "scaled_max"]]
    check(np.isfinite(scale).all().all() and (scale >= 0).all().all(), "Invalid prediction differences")
    check((direct.scaled_max + 1e-12 >= direct.scaled_rms).all(), "Invalid prediction discrepancy")
    matched = checked["replay"][1]["replay"]
    check((matched.scaled_max < 1e-5).all() and set(matched.protocol) == set(PROTOCOLS), "Replay mismatch")
    audit_splits = checked["audit"][1]["splits"]
    index = ["suite", "name", "split"]
    hashed = main.files[index + ["data_sha"]].drop_duplicates().set_index(index).sort_index()
    check(hashed.data_sha.equals(audit_splits.set_index(index).sort_index().data_sha), "Different split inputs")
    return {key: frames for key, (_, frames) in checked.items()}


# ---- Tables and contrasts
def _frames(reports: dict[str, Report], audits: dict[str, dict[str, pd.DataFrame]]) -> dict[str, pd.DataFrame]:
    main = reports["main"]
    summary, paired = screened_summaries(main.tables)
    primary_summary = pd.concat([main.summary, summary], ignore_index=True)
    primary_paired = pd.concat([main.paired, paired], ignore_index=True)
    main_rows = primary_summary.method.isin(PRIMARY)
    supplements = [primary_summary[~main_rows].assign(experiment="main")]
    comparisons = [primary_paired.assign(experiment="main")]
    for name, report in reports.items():
        if name == "main":
            continue
        # Keep all 13 arms in the raw reports. The review CSV exposes all four
        # primary arms of every setting and only names the new configuration.
        relevant = report.summary[report.summary.method.isin(PRIMARY)]
        supplements.append(relevant.assign(experiment=name))
        comparisons.append(report.paired[report.paired.vs.isin(PRIMARY)].assign(experiment=name))
    fresh = audits["unseen"]
    supplements.append(fresh["summary"].assign(experiment="unseen"))
    comparisons.append(fresh["paired"].assign(experiment="unseen"))
    seed_rows, seed_summary = seed_tables(main)
    audit = audits["audit"]["by_table"]
    access = access_table(reports)
    frames = dict(
        access=access, access_pairs=access_contrasts(access), metrics=metric_rows(main.tables),
        tables=main_table(main, audit), summary=primary_summary[main_rows],
        paired=pd.concat(comparisons, ignore_index=True), controls=control_table(main), stages=stage_table(main),
        mechanism=mechanism_table(main), blend_bounds=blend_bounds(main.tables),
        losses=audits["diagnostics"]["losses"].rename(columns={"name": "dataset"}),
        view_tradeoffs=view_tradeoffs(main.tables), other_summary=pd.concat(supplements, ignore_index=True),
        budgets=budget_table(reports), costs=cost_table(reports),
        readers=reader_table(reports), reader_pairs=reader_contrasts(reports),
        unseen=unseen_table(fresh["tables"], audit),
        seeds=seed_rows, seed_summary=seed_summary, replay=audits["replay"]["replay"],
        native=audits["precision"]["precision"], overlap=audits["overlap"]["matches"],
    )
    expected = dict(tables=226, controls=226, readers=226, seeds=678, unseen=226, budgets=452, stages=904,
                    access=226, access_pairs=24, metrics=48, blend_bounds=8, view_tradeoffs=12, losses=1582)
    for name, n in expected.items():
        check(len(frames[name]) == n, "Incomplete " + name)
    check(frames["tables"].screened.sum() == 76, "Missing screened group")
    return frames


def _scalar(value: object) -> object:
    if pd.isna(value):
        return None
    if isinstance(value, float):
        if value == float("inf"):
            return "∞"
        if value == -float("inf"):
            return "−∞"
        return float(f"{value:.14g}")
    return value


def _card_json(frames: dict[str, pd.DataFrame]) -> str:
    """Store columns once. Use full source CSVs for precise arithmetic."""
    payload = {}
    names = ("tables", "summary", "paired", "controls", "seeds", "readers", "budgets", "unseen", "stages", "access", "losses")
    for name in names:
        if name not in frames:
            continue
        data = frames[name]
        if name == "paired":
            data = data[(data.experiment == "main") & data.vs.isin(PRIMARY)]
        # Format only for the standalone review. Preserve nonzero errors
        # near zero and distinguish a true infinite ratio from missing data.
        values = [[_scalar(v) for v in row] for row in data.itertuples(index=False, name=None)]
        payload[name] = dict(cols=list(data.columns), rows=values)
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")


def render_card(frames: dict[str, pd.DataFrame]) -> str:
    """Embed a self-contained read-only copy of the aggregate data."""
    text = TEMPLATE.read_text(encoding="utf-8")
    marker = "<!--RARS_DATA-->"
    check(text.count(marker) == 1, "Expected a single data slot")
    return text.replace(marker, _card_json(frames))


# ---- Portable releases. Bundle only tabular results and digests. No data rows or predictions.
def _write(path: Path, value: str) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf-8", newline="\n") as fp:
        fp.write(value)


def _add(zipped: ZipFile, name: str, source: Path) -> None:
    info = ZipInfo(name)
    info.compress_type = ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    zipped.writestr(info, source.read_bytes())


def _raw_bundle(path: Path, reports: dict[str, Report]) -> None:
    by_name = {key: r.folder for key, r in reports.items()}
    root = reports["main"].folder.parent
    by_name.update({key: root / key for key in ARTIFACTS})
    with ZipFile(path, mode="x") as zipped:
        for key, source in by_name.items():
            manifest = source / "manifest.json"
            hashes = json.loads(manifest.read_text())["artifacts"]
            _add(zipped, key + "/manifest.json", manifest)
            for name, digest in sorted(hashes.items()):
                check(file_hash(source / name) == digest, "Changed release artifact")
                _add(zipped, key + "/" + name, source / name)


# ---- Rebuild from a portable bundle, without accessing the original prediction tree
RELEASE_MANIFEST = Path("docs/rars_regression/manifest.json")
BUNDLE = "rars_regression_evidence.zip"


def _restore(source: Path, root: Path) -> dict[str, str]:
    """Unpack exactly the expected reports into a fresh, caller-owned temporary directory."""
    meta = json.loads((source / RELEASE_MANIFEST).read_text(encoding="utf-8"))
    bundle = source / BUNDLE
    check(file_hash(bundle) == meta["evidence"][BUNDLE], "Evidence checksum mismatch")
    check(set(meta["runs"]) == set(RUNS), "Incomplete run list")
    runs = {key: experiment(meta["runs"][key]["name"]).name for key in RUNS}
    check(len(set(runs.values())) == len(runs), "Duplicate run name")
    folders = {key: root / name / "report" for key, name in runs.items()}
    folders.update({key: root / runs["main"] / key for key in ARTIFACTS})
    targets = {}
    for key, folder in folders.items():
        targets[key + "/manifest.json"] = folder / "manifest.json"
        for stem in ARTIFACTS.get(key, REPORT_FILES):
            targets[f"{key}/{stem}.csv"] = folder / (stem + ".csv")
    with ZipFile(bundle) as archive:
        names = archive.namelist()
        check(len(names) == len(targets) and set(names) == set(targets), "Unexpected or missing report files")
        # All destination paths are constructed above. Never extract arbitrary archive members.
        for key, dest in targets.items():
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(key) as src, dest.open("xb") as output:
                copyfileobj(src, output)
    for key in runs:
        check(file_hash(folders[key] / "manifest.json") == meta["runs"][key]["sha256"], "Wrong report manifest")
    return runs


def publish(dest: Path, reports: dict[str, Report]) -> None:
    """Export paper assets under dest/docs and create the full compressed evidence set."""
    audits = _audits(reports["main"])
    frames = _frames(reports, audits)
    root = dest / "docs"
    dest.mkdir(exist_ok=False)
    for name, frame in frames.items():
        path = root / (f"rars_regression_{name}.csv" if name in ("tables", "summary")
                       else f"rars_regression/{name}.csv")
        _write(path, frame.to_csv(index=False, lineterminator="\n", float_format="%.15g"))
    _write(root / "rars_regression.html", render_card(frames))
    chart = contrasts(frames["summary"], reports["main"].paired)
    _write(root / "figures/rars_regression_effects.svg", chart)
    budgets = pd.concat((reports[k].summary.assign(experiment=k) for k in ("main", "eighth", "half")))
    _write(root / "figures/rars_regression_budgets.svg", frontier(budgets))
    bundle = dest / BUNDLE
    _raw_bundle(bundle, reports)
    sources = [Path(__file__), TEMPLATE, *sorted(SCRIPTS.glob("_rars_reg_*.py")),
               *sorted(SCRIPTS.glob("*rars_regression*.py")), SCRIPTS / "study_rars_reg_reader.py",
               SCRIPTS / "study_rars_reg_access.py", SCRIPTS / "check_rars_reg_overlap.py",
               SCRIPTS / "report_rars_reg_reader.py", SCRIPTS / "run_rars_reference.py",
               SCRIPTS / "check_rars_reg_precision.py", SCRIPTS / "run_rars_regression.sh"]
    manifest = dict(
        runs={k: dict(name=r.folder.parent.name, sha256=r.digest, archives=r.manifest["files"],
                      scored_rows=len(r.scores)) for k, r in reports.items()},
        code={p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in sorted(set(sources))},
        environment=reports["main"].manifest["environment"], checkpoint=reports["main"].manifest["checkpoint"],
        predictions=FINGERPRINTS, evidence={bundle.name: file_hash(bundle)},
        docs={p.relative_to(root).as_posix(): file_hash(p) for p in sorted(root.rglob("*")) if p.is_file()},
    )
    _write(dest / RELEASE_MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print("Release", dest.name, "bundle", manifest["evidence"], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", required=True, help="Fresh directory name under RARS_RESULTS")
    parser.add_argument("--from-release", help="Rebuild from an existing release manifest and ZIP alone")
    for key, name in RUNS.items():
        parser.add_argument("--" + key.replace("_", "-"), help=f"Run name, default {name}")
    args = parser.parse_args()
    dest = experiment(args.dest)
    if dest.exists():
        raise FileExistsError("Supply a fresh --dest name")
    if args.from_release is None:
        publish(dest, _inputs({key: getattr(args, key) or name for key, name in RUNS.items()}))
        return
    if any(getattr(args, key) is not None for key in RUNS):
        parser.error("--from-release obtains all run names from its manifest")
    source = experiment(args.from_release)
    with TemporaryDirectory(dir=dest.parent) as temp:
        root = Path(temp)
        runs = _restore(source, root)
        publish(dest, _inputs(runs, root=root))
    check(file_hash(dest / RELEASE_MANIFEST) == file_hash(source / RELEASE_MANIFEST),
          "Rebuilt code, tables, figures or evidence differ from the original release")
    print("Exact release match", args.from_release, flush=True)


if __name__ == "__main__":
    main()
