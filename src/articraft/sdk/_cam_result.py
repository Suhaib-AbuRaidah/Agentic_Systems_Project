from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

LINKED_CAM_RESULT = "articraft-cam-result-v1"


def add_cam_aliases(result: dict[str, Any]) -> None:
    """Expose the legacy single-CAM fields on a complete result."""
    mechanism, validation = result["mechanism"], result["validation"]
    if len(result["cam_geometries"]) == 1:
        result["cam_geometry"] = next(iter(result["cam_geometries"].values()))
        validation["cam"] = next(iter(validation["cams"].values()))
        mechanism.setdefault("cam", mechanism["cams"][0])
    else:
        result.pop("cam_geometry", None)
        validation.pop("cam", None)
        mechanism.pop("cam", None)


def summarize_cam_validation(validation: dict[str, Any]) -> dict[str, Any]:
    contact = validation["contact"]
    return {
        "cam_contact_pass": validation["cam_contact_pass"],
        "min_profile_radius": validation["min_profile_radius"],
        "max_profile_radius": validation["max_profile_radius"],
        "max_contact_gap_length_units": contact.get("max_contact_gap_length_units"),
        "max_overlap_area_length_units_squared": contact.get(
            "max_overlap_area_length_units_squared"
        ),
        "peak_pressure_angle_degrees_estimate": contact.get("peak_pressure_angle_degrees_estimate"),
        "min_abs_profile_curvature_radius_length_units_estimate": contact.get(
            "min_abs_profile_curvature_radius_length_units_estimate"
        ),
        "warnings": validation["warnings"],
    }


def load_cam_result(path: Path | str, *, workspace: Path | None = None) -> dict[str, Any]:
    """Load a linked or inline CAM result as a complete synthesis report."""
    path = Path(path).resolve()
    root = workspace.resolve() if workspace is not None else None

    def checked(candidate: Path) -> Path:
        resolved = candidate.resolve()
        if root is not None and not resolved.is_relative_to(root):
            raise ValueError(f"CAM result path must stay inside the run workspace: {candidate}")
        return resolved

    saved = json.loads(checked(path).read_bytes())
    if saved.get("format") != LINKED_CAM_RESULT:
        return saved

    def read_reference(field: str) -> bytes:
        reference = Path(saved[field])
        if reference.is_absolute():
            raise ValueError(f"Expected a relative {field} in the CAM result")
        return checked(path.parent / reference).read_bytes()

    planar = read_reference("planar_result_path")
    if hashlib.sha256(planar).hexdigest() != saved["planar_result_sha256"]:
        raise ValueError("The planar result changed after CAM finalization")
    result = json.loads(planar)
    mechanism = result["mechanism"]
    mechanism.setdefault("units", "m")
    if "cams" in saved:
        mechanism["cams"] = saved["cams"]
    checks = json.loads(read_reference("diagnostics_path"))
    result["validation"].update(
        cams=checks, cam_contact_pass=saved["validation"]["cam_contact_pass"]
    )
    result.update(
        status=saved["status"],
        cam_geometries=json.loads(read_reference("profiles_path")),
        cam_finalization=saved["cam_finalization"],
        cam_task_digest=saved["cam_task_digest"],
    )
    add_cam_aliases(result)
    return result
