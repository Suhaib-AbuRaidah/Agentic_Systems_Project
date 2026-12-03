from __future__ import annotations

import json
from typing import Any

from articraft.agent.tools._core import Tool, ToolContext, schema, workspace_path
from articraft.agent.tools._mechanism_files import save_mechanism_json


async def run(context: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    from articraft.sdk._cam_result import load_cam_result
    from articraft.sdk.special_mechanisms.rack_and_pinion import (
        finalize_rack_and_pinion,
        prepare_rack_and_pinion,
    )

    operation = args["operation"]
    if operation not in ("prepare", "finalize"):
        raise ValueError("operation must be prepare or finalize")
    task = workspace_path(context.workspace, str(args["task_path"]))
    if not task.is_file():
        raise ValueError("Rack-and-pinion task JSON does not exist")
    specification = json.loads(task.read_text())
    if operation == "prepare":
        prepared = prepare_rack_and_pinion(specification)
        return {
            "status": prepared["status"],
            "fragment_path": save_mechanism_json(
                context.workspace,
                "rack_output",
                "planar_fragment.json",
                prepared["planar_fragment"],
            ),
        }
    if "planar_result_path" not in args:
        raise ValueError("finalize requires planar_result_path")
    result = workspace_path(context.workspace, str(args["planar_result_path"]))
    if not result.is_file():
        raise ValueError("Planar or CAM synthesis result JSON does not exist")
    gear_selection = None
    if "gear_result_path" in args:
        gears = workspace_path(context.workspace, str(args["gear_result_path"]))
        if not gears.is_file():
            raise ValueError("Gear-pair finalization JSON does not exist")
        gear_selection = json.loads(gears.read_text())
    finalized = finalize_rack_and_pinion(
        specification, load_cam_result(result, workspace=context.workspace), gear_selection
    )
    response = {
        "status": finalized["status"],
        "result_path": save_mechanism_json(
            context.workspace, "rack_output", "result.json", finalized
        ),
    }
    if "reason" in finalized:
        response["reason"] = finalized["reason"]
    if finalized["status"] == "repeat_planar_synthesis":
        response["next_step"] = (
            "Read requirement deviations and rolling residuals in result_path. If the candidate "
            "meets the requirements, merge its realizable_planar_fragment, repeat the shared "
            "planar solve, and finalize again."
        )
    return response


TOOL = Tool(
    "synthesize_rack_and_pinion",
    schema(
        "synthesize_rack_and_pinion",
        "Prepare planar rack-and-pinion constraints or finalize common tooth geometry and rack "
        "travel from the shared planar result. Returns workspace paths to the fragment or "
        "construction report. Read docs/sdk/common/55_rack_and_pinion_synthesis.md. "
        "Construct solids in main.py.",
        {
            "operation": {"type": "string", "enum": ["prepare", "finalize"]},
            "task_path": {"type": "string", "description": "Rack-specific workspace task JSON."},
            "planar_result_path": {
                "type": "string",
                "description": "Successful planar or CAM result JSON, required for finalize.",
            },
            "gear_result_path": {
                "type": "string",
                "description": "Saved gear-pair finalization JSON for a shared physical pinion.",
            },
        },
        ["operation", "task_path"],
    ),
    run,
)
