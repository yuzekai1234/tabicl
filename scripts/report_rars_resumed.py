"""Reconstruct complete development contrasts without overwriting failed jobs.

    python scripts/report_rars_resumed.py integral recint

If original run i has failures, fix<run> must replay exactly the missing IDs.
The reconstructed directory keeps raw metrics and the filenames of every log used.
The original command and retry (including explicit --indices) are both retained.
"""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path

from report_rars_lab import ROOT, load, report


# ---- Validation and recovery
def records(folder: Path) -> dict[int, dict]:
    """Read a completed run even if per-task records show a memory failure."""
    if (folder / "exit").read_text().strip() != "0":
        raise ValueError("Workers did not finish")
    rows = {}
    for path in folder.glob("part_*.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["id"] in rows:
                raise ValueError(f"Duplicate task {path}")
            rows[row["id"]] = row
    return rows


def restored(folder: Path, fix: Path, dest: Path) -> None:
    """Require a one-to-one retry only for failed tasks. Never select from valid results."""
    rows = records(folder)
    if set(rows) != set(range(238)):
        raise ValueError("Incomplete original task catalog")
    missing = {i for i, row in rows.items() if "error" in row}
    sources = [folder]
    if missing:
        updated = records(fix)
        if set(updated) != missing:
            raise ValueError(f"Wrong replacement set {set(updated)} vs {missing}")
        old = shlex.split((folder / "command").read_text())
        new = shlex.split((fix / "command").read_text())
        k = new.index("--indices")
        if old[2:] != new[2:k] or set(map(int, new[k+1:])) != missing:
            raise ValueError(f"Commands differ {old} vs {new}")
        for i, row in updated.items():
            if "error" in row or rows[i]["dataset"] != row["dataset"]:
                raise ValueError(f"Failed replay {i}")
        rows.update(updated)
        sources.append(fix)
    dest.mkdir(exist_ok=False)
    manifest = {"replayed": sorted(missing), "sources": [s.name for s in sources]}
    (dest / "sources.json").write_text(json.dumps(manifest, indent=2))
    for f in sources:
        for key in ("command", "hashes"):
            (dest / f"{f.name}_{key}").write_bytes((f / key).read_bytes())
    (dest / "part_0.jsonl").write_text("".join(json.dumps(rows[j], allow_nan=False)+"\n" for j in sorted(rows)))
    data = load(dest)
    summary = report(data)
    if not (summary.n == 238).all():
        raise ValueError("At least one arm is missing")
    data.to_csv(dest / "scores.csv", index=False)
    summary.to_csv(dest / "summary.csv")
    (dest / "exit").write_text("0\n")
    print(dest.name, manifest)


def main() -> None:
    """Generate one recovered panel at a time."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("dest")
    args = parser.parse_args()
    if not all(name.isalnum() for name in (args.source, args.dest)):
        raise ValueError("Invalid run name")
    for j in range(1, 4):
        origin = args.source+str(j)
        restored(ROOT / origin, ROOT / ("fix"+origin), ROOT / (args.dest+str(j)))


if __name__ == "__main__":
    main()
