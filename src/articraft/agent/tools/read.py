from __future__ import annotations

import mimetypes
from typing import Any

from articraft.agent.tools._core import Tool, ToolContext, display_path, readable_path, schema

MAX_READ_CHARS = 12_000


async def run(context: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    path = readable_path(context.workspace, str(args["path"]))
    path_label = display_path(context.workspace, path)
    mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    if mime_type.startswith("image/"):
        raise ValueError(f"{path_label} is an image; use view_image")

    offset = int(args.get("offset", 1))
    column = int(args.get("column", 1))
    limit = args.get("limit")
    if offset < 1:
        raise ValueError("offset must be >= 1")
    if column < 1:
        raise ValueError("column must be >= 1")
    if limit is not None and int(limit) < 1:
        raise ValueError("limit must be >= 1")

    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    end = len(lines) if limit is None else min(len(lines), offset - 1 + int(limit))
    if offset <= len(lines) and column > len(lines[offset - 1]) + 1:
        raise ValueError("column is past the end of the selected line")
    result: dict[str, Any] = {"path": path_label}
    selected = []
    remaining = MAX_READ_CHARS
    for index in range(offset, end + 1):
        prefix = f"L{index}: "
        start = column - 1 if index == offset else 0
        line = lines[index - 1]
        available = remaining - len(prefix) - (1 if selected else 0)
        if len(line) - start > available:
            count = max(0, available)
            if count:
                selected.append(prefix + line[start : start + count])
            result.update(truncated=True, next={"offset": index, "column": start + count + 1})
            break
        selected.append(prefix + line[start:])
        remaining = available - (len(line) - start)
    result["text"] = "\n".join(selected)
    return result


TOOL = Tool(
    "read",
    schema(
        "read",
        "Read line-numbered workspace files or SDK docs. Output is capped at 12,000 characters. "
        "If truncated, pass the returned next offset and column to continue. For large solver "
        "JSON files, use Python to extract the fields you need. Use view_image for images.",
        {
            "path": {
                "type": "string",
                "description": "Path to the file inside the run workspace. Relative paths are resolved against the workspace.",
            },
            "offset": {
                "type": "integer",
                "description": "1-based line offset for text reads. Defaults to 1.",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of lines to read, subject to the character cap.",
            },
            "column": {"type": "integer", "description": "1-based column on the first line."},
        },
        ["path"],
    ),
    run,
    supports_parallel=True,
)
