"""Merge prepared special-mechanism JSON files into a planar topology task."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def merge_fragment(task: dict[str, Any], fragment: dict[str, Any]) -> None:
    if fragment.get("units", "m") != task.get("units", "m"):
        raise ValueError("Use the same length units for the topology and every fragment")

    if "pitch_radii" in fragment:
        radii = task.setdefault("pitch_radii", {})
        for name, radius in fragment["pitch_radii"].items():
            if name in radii and radii[name] != radius:
                raise ValueError(f"Conflicting pitch radius {name!r}")
            radii[name] = radius

    for field in ("transmissions", "cams"):
        if field in fragment:
            records = {record["id"]: record for record in task.get(field, [])}
            for record in fragment[field]:
                name = record["id"]
                if name in records and records[name] != record:
                    raise ValueError(f"Conflicting {field} definition {name!r}")
                records[name] = record
            task[field] = list(records.values())

    if "geometry_constraints" in fragment:
        task.setdefault("geometry_constraints", []).extend(fragment["geometry_constraints"])
    if "options" in fragment:
        options = task.setdefault("options", {})
        options["verify_substeps"] = max(
            options.get("verify_substeps", 0), fragment["options"]["verify_substeps"]
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topology", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("fragments", type=Path, nargs="+")
    args = parser.parse_args()

    task = json.loads(args.topology.read_text())
    for path in args.fragments:
        merge_fragment(task, json.loads(path.read_text()))
    args.output.write_text(json.dumps(task, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
