from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from articraft.agent.tools._core import workspace_path


def save_mechanism_json(
    workspace: Path, directory: str, filename: str, data: dict[str, Any]
) -> str:
    """Save one tool output and return its workspace-relative path."""
    root = workspace.resolve()
    path = workspace_path(root, f"{directory}/{uuid.uuid4().hex[:12]}/{filename}")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path.relative_to(root).as_posix()
