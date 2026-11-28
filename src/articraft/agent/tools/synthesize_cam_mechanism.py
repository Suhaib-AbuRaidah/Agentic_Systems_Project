from __future__ import annotations

import json
import math
import sys
import uuid
from typing import Any

from articraft.agent.tools._core import Tool, ToolContext, schema, workspace_path
from articraft.agent.tools._solver_worker import run_solver_worker


async def run(context: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    root = context.workspace.resolve()
    task = workspace_path(root, str(args["task_path"]))
    timeout = float(args.get("timeout_seconds", 180))
    if not math.isfinite(timeout) or not 0 < timeout <= 900:
        raise ValueError("timeout_seconds must be positive and at most 900")
    if not task.is_file():
        raise ValueError("Cam mechanism task JSON does not exist")
    output = workspace_path(root, f"cam_output/{uuid.uuid4().hex[:12]}")
    output.mkdir(parents=True)
    result = output / "result.json"
    request = {
        "kind": "cam",
        "task": task.relative_to(root).as_posix(),
        "output": output.relative_to(root).as_posix(),
    }
    (context.run_dir / "trajectory_request.json").write_text(json.dumps(request) + "\n")
    context.successful_compile_digest = None

    print(f"[trajectory] Cam synthesis: {request['task']} (timeout {timeout:g}s)", file=sys.stderr)
    response = await run_solver_worker(
        "articraft.agent.workspace.cam_synthesis_worker",
        root,
        result,
        timeout,
        str(task),
        str(result),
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
    success = report["status"] == "success"
    geometry = report["cam_geometry"]
    validation = report["validation"]
    cam_validation = validation["cam"]
    contact = cam_validation["contact"]
    return {
        "status": "success" if success else "needs_revision",
        "units": geometry["units"],
        "design_changes": report["design_changes"],
        "body_local_dimensions": report["body_local_dimensions"],
        "cam_geometry": {
            key: geometry[key]
            for key in ("cam_body", "center_local_xy", "thickness", "bore_radius")
        },
        "validation": {
            "continuation_pass": validation["continuation_pass"],
            "target_position_max_length_units": validation["target_position_max_length_units"],
            "target_orientation_max_radians": validation["target_orientation_max_radians"],
            "cam_contact_pass": cam_validation["cam_contact_pass"],
            "min_profile_radius": cam_validation["min_profile_radius"],
            "max_profile_radius": cam_validation["max_profile_radius"],
            "max_contact_gap_length_units": contact.get("max_contact_gap_length_units"),
            "max_overlap_area_length_units_squared": contact.get(
                "max_overlap_area_length_units_squared"
            ),
            "warnings": validation["warnings"] + cam_validation["warnings"],
        },
        "result_path": result.relative_to(root).as_posix(),
        "next_step": (
            "Use the saved result to build the cam and optimized joint geometry. Define "
            "cam_targets from the actual CAD features, check clearance along the saved motion, "
            "and compile."
            if success
            else "Inspect the failed kinematic or contact checks, revise the task, and rerun."
        ),
    }


TOOL = Tool(
    "synthesize_cam_mechanism",
    schema(
        "synthesize_cam_mechanism",
        "Fit a planar mechanism to sampled motion and synthesize an external rotating disc cam "
        "from its follower contact footprints. Returns optimized dimensions and a workspace "
        "file with the cam profile, motion, and validation. Read "
        "docs/sdk/common/44_cam_synthesis.md. Run by itself.",
        {
            "task_path": {
                "type": "string",
                "description": "Cam mechanism task JSON in the workspace.",
            },
            "timeout_seconds": {"type": "number", "description": "Default 180, maximum 900."},
        },
        ["task_path"],
    ),
    run,
)
