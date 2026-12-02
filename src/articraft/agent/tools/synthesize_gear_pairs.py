from __future__ import annotations

import json
from typing import Any

from articraft.agent.tools._core import Tool, ToolContext, schema, workspace_path


async def run(context: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    from articraft.sdk.special_mechanisms.gear_pair import finalize_gear_pairs, prepare_gear_pairs

    operation = args["operation"]
    if operation not in ("prepare", "finalize"):
        raise ValueError("operation must be prepare or finalize")
    task = workspace_path(context.workspace, str(args["task_path"]))
    if not task.is_file():
        raise ValueError("Gear-pair task JSON does not exist")
    specification = json.loads(task.read_text())
    if operation == "prepare":
        return prepare_gear_pairs(specification)
    if "planar_result_path" not in args:
        raise ValueError("finalize requires planar_result_path")
    result = workspace_path(context.workspace, str(args["planar_result_path"]))
    if not result.is_file():
        raise ValueError("Planar synthesis result JSON does not exist")
    finalized = finalize_gear_pairs(specification, json.loads(result.read_text()))
    if finalized["status"] == "repeat_planar_synthesis":
        finalized["next_step"] = (
            "Review requirement deviations and tooth indexing errors. Apply the realizable "
            "fragment, repeat planar synthesis, and finalize again before building solids."
        )
    return finalized


TOOL = Tool(
    "synthesize_gear_pairs",
    schema(
        "synthesize_gear_pairs",
        "Prepare special-mechanism planar constraints for external spur pairs, or finalize "
        "integer teeth and common modules after planar synthesis. Read "
        "docs/sdk/common/54_gear_pair_synthesis.md. Construct solids in main.py.",
        {
            "operation": {"type": "string", "enum": ["prepare", "finalize"]},
            "task_path": {"type": "string", "description": "Gear-specific workspace task JSON."},
            "planar_result_path": {
                "type": "string",
                "description": "Successful planar synthesis result JSON, required for finalize.",
            },
        },
        ["operation", "task_path"],
    ),
    run,
)
