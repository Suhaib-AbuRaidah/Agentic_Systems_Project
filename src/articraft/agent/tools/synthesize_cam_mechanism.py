from __future__ import annotations

import hashlib
import json
import math
import sys
import uuid
from pathlib import Path
from typing import Any

from articraft.agent.tools._core import Tool, ToolContext, schema, workspace_path
from articraft.agent.tools._mechanism_files import save_mechanism_json
from articraft.agent.tools._solver_worker import run_solver_worker


def _source_task(root: Path, args: dict, request_path: Path, result: Path) -> Path | None:
    """Find the original planar task when its digest can be verified."""
    digest = json.loads(result.read_text()).get("task_digest")
    if "planar_task_path" in args:
        task = workspace_path(root, str(args["planar_task_path"]))
        if not task.is_file() or hashlib.sha256(task.read_bytes()).hexdigest() != digest:
            raise ValueError("Planar task does not match the saved synthesis result")
        return task
    if digest and request_path.is_file():
        request = json.loads(request_path.read_text())
        if request.get("kind") in ("planar", "cam"):
            task = workspace_path(root, request["task"])
            if task.is_file() and hashlib.sha256(task.read_bytes()).hexdigest() == digest:
                return task
            if request.get("output") == result.parent.relative_to(root).as_posix():
                raise ValueError("Planar task changed since synthesis")
    return None


def _cam_summary(validation: dict) -> dict:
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


async def run(context: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    root = context.workspace.resolve()
    task = workspace_path(root, str(args["task_path"]))
    operation = args.get("operation", "standalone")
    if operation not in ("prepare", "finalize", "standalone"):
        raise ValueError("operation must be prepare, finalize, or standalone")
    if not task.is_file():
        raise ValueError("Cam mechanism task JSON does not exist")
    if operation == "prepare":
        from articraft.sdk.special_mechanisms.cam import prepare_cam_mechanism

        prepared = prepare_cam_mechanism(json.loads(task.read_text()))
        return {
            "status": prepared["status"],
            "fragment_path": save_mechanism_json(
                root, "cam_output", "planar_fragment.json", prepared["planar_fragment"]
            ),
            "post_solve_checks": prepared["post_solve_checks"],
        }
    timeout = float(args.get("timeout_seconds", 180))
    if not math.isfinite(timeout) or not 0 < timeout <= 900:
        raise ValueError("timeout_seconds must be positive and at most 900")

    request_path = context.run_dir / "trajectory_request.json"
    planar_result = None
    source_task: Path | None = task
    if operation == "finalize":
        if "planar_result_path" not in args:
            raise ValueError("finalize requires planar_result_path")
        planar_result = workspace_path(root, str(args["planar_result_path"]))
        if not planar_result.is_file():
            raise ValueError("Planar synthesis result JSON does not exist")
        source_task = _source_task(root, args, request_path, planar_result)

    output = workspace_path(root, f"cam_output/{uuid.uuid4().hex[:12]}")
    output.mkdir(parents=True)
    result = output / "result.json"
    print(
        f"[trajectory] CAM {operation}: {task.relative_to(root)} (timeout {timeout:g}s)",
        file=sys.stderr,
    )
    response = await run_solver_worker(
        "articraft.agent.workspace.cam_synthesis_worker",
        root,
        result,
        timeout,
        str(task),
        str(result),
        *([str(planar_result)] if planar_result is not None else []),
    )
    if response is None:
        return {"status": "error", "error": "cam synthesis timed out", "timed_out": True}
    returncode, _, errors = response
    if returncode != 0:
        result.unlink(missing_ok=True)
        return {"status": "error", "error": "cam synthesis worker failed", "details": errors}

    report = json.loads(result.read_text())
    if report["status"] == "solver_failed":
        return {"status": "error", "error": report["error"]}
    if source_task is not None:
        if hashlib.sha256(source_task.read_bytes()).hexdigest() != report["task_digest"]:
            raise ValueError("Source task changed during CAM synthesis")
        request = {
            "kind": "cam",
            "task": source_task.relative_to(root).as_posix(),
            "output": output.relative_to(root).as_posix(),
        }
        if operation == "finalize":
            request["cam_task"] = task.relative_to(root).as_posix()
        request_path.write_text(json.dumps(request) + "\n")
        context.successful_compile_digest = None

    success = report["status"] == "success"
    validation = report["validation"]
    result_path = result.relative_to(root).as_posix()
    if operation == "finalize":
        return {
            "status": "ready" if success else "needs_revision",
            "result_path": result_path,
            "registered_for_compile": source_task is not None,
            "next_step": (
                "Use the saved CAM profiles and optimized joint geometry in main.py, "
                "and define cam_targets from the actual CAD features."
                if success
                else "Inspect validation.cams in result_path. Revise the CAM profile requirements "
                "or repeat the shared planar solve if the mechanism must change."
            ),
        }
    geometries = {
        name: {
            key: data[key] for key in ("cam_body", "center_local_xy", "thickness", "bore_radius")
        }
        for name, data in report["cam_geometries"].items()
    }
    checks = {name: _cam_summary(data) for name, data in validation["cams"].items()}
    response = {
        "status": "success" if success else "needs_revision",
        "units": report["mechanism"]["units"],
        "design_changes": report["design_changes"],
        "body_local_dimensions": report["body_local_dimensions"],
        "cam_geometries": geometries,
        "validation": {
            "continuation_pass": validation["continuation_pass"],
            "target_position_max_length_units": validation["target_position_max_length_units"],
            "target_orientation_max_radians": validation["target_orientation_max_radians"],
            "cam_contact_pass": validation["cam_contact_pass"],
            "cams": checks,
            "warnings": validation["warnings"],
        },
        "result_path": result_path,
        "registered_for_compile": source_task is not None,
        "next_step": (
            "Use the saved result to build the cam profiles and optimized joint geometry. Define "
            "cam_targets from the actual CAD features, check clearance along the saved motion, "
            "and compile."
            if success
            else "Inspect the post-solve CAM checks and revise the geometry or planar task."
        ),
    }
    if len(geometries) == 1:
        response["cam_geometry"] = next(iter(geometries.values()))
        single = next(iter(checks.values()))
        response["validation"].update(single)
        response["validation"]["warnings"] = validation["warnings"] + single["warnings"]
    return response


TOOL = Tool(
    "synthesize_cam_mechanism",
    schema(
        "synthesize_cam_mechanism",
        "Prepare disc CAM constraints, then finalize swept profiles from a saved planar solve. "
        "Returns workspace paths to the fragment or profile report. "
        "Omit operation for the legacy single-CAM workflow. Read docs/sdk/common/44_cam_synthesis.md. "
        "Build solids in main.py.",
        {
            "task_path": {
                "type": "string",
                "description": "CAM-specific JSON for prepare/finalize or the full legacy standalone task.",
            },
            "operation": {"type": "string", "enum": ["prepare", "finalize", "standalone"]},
            "planar_result_path": {
                "type": "string",
                "description": "Saved planar result JSON, required for finalize.",
            },
            "planar_task_path": {
                "type": "string",
                "description": "Original planar task for compile registration if it cannot be inferred.",
            },
            "timeout_seconds": {"type": "number", "description": "Default 180, maximum 900."},
        },
        ["task_path"],
    ),
    run,
)
