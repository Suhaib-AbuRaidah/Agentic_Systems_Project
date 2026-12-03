"""Run disc-cam synthesis in the workspace's isolated solver process."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from articraft.agent.workspace._synthesis_report import write_synthesis_report
from articraft.sdk._cam_result import LINKED_CAM_RESULT, summarize_cam_validation


def _write_linked_result(
    output: Path,
    report: dict[str, Any],
    planar_path: Path,
    planar_data: bytes,
    planar: dict[str, Any],
) -> None:
    profiles = output.with_name("cam_profiles.json")
    diagnostics = output.with_name("cam_diagnostics.json")
    checks = report["validation"]["cams"]
    cams = report["mechanism"]["cams"]
    manifest = {
        "format": LINKED_CAM_RESULT,
        "status": report["status"],
        "planar_result_path": Path(os.path.relpath(planar_path, output.parent)).as_posix(),
        "planar_result_sha256": hashlib.sha256(planar_data).hexdigest(),
        "profiles_path": profiles.name,
        "diagnostics_path": diagnostics.name,
        "cam_task_digest": report["cam_task_digest"],
        "cam_finalization": report["cam_finalization"],
        "validation": {
            "cam_contact_pass": report["validation"]["cam_contact_pass"],
            "cams": {name: summarize_cam_validation(check) for name, check in checks.items()},
        },
    }
    if "task_digest" in report:
        manifest["task_digest"] = report["task_digest"]
    if cams != planar["mechanism"].get("cams"):
        manifest["cams"] = cams
    write_synthesis_report(profiles, report["cam_geometries"])
    write_synthesis_report(diagnostics, checks)
    write_synthesis_report(output, manifest)


def main(task: Path, output: Path, planar_result: Path | None = None) -> None:
    raw = task.read_bytes()
    specification = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    if planar_result is None:
        from articraft.sdk._cam_synthesis import synthesize_cam_mechanism

        report = synthesize_cam_mechanism(specification)
        report["task_digest"] = digest
    else:
        from articraft.sdk.special_mechanisms.cam import finalize_cam_mechanism

        planar_data = planar_result.read_bytes()
        planar = json.loads(planar_data)
        if planar.get("format") == LINKED_CAM_RESULT:
            raise ValueError("Finalize the CAM with the shared planar result path")
        report = finalize_cam_mechanism(specification, planar)
        report["cam_task_digest"] = digest
    if task.read_bytes() != raw:
        raise ValueError("Cam task changed during synthesis")
    if planar_result is None:
        write_synthesis_report(output, report)
    else:
        if planar_result.read_bytes() != planar_data:
            raise ValueError("Planar result changed during CAM finalization")
        _write_linked_result(output, report, planar_result, planar_data, planar)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv) > 3 else None)
