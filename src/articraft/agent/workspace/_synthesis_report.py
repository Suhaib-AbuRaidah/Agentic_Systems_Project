from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_LINE_WIDTH = 512


def write_synthesis_report(path: Path, report: dict[str, Any]) -> None:
    """Save compact JSON with line breaks between tokens for paged reads."""
    encoder = json.JSONEncoder(separators=(",", ":"), allow_nan=False)
    lines: list[str] = []
    line: list[str] = []
    width = 0
    for chunk in encoder.iterencode(report):
        if line and width + len(chunk) > _LINE_WIDTH:
            lines.append("".join(line))
            line.clear()
            width = 0
        line.append(chunk)
        width += len(chunk)
    lines.append("".join(line))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
