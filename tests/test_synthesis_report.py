from __future__ import annotations

import json
from pathlib import Path

from articraft.agent.workspace._synthesis_report import write_synthesis_report


def test_synthesis_report_keeps_exact_data_on_short_lines(tmp_path: Path) -> None:
    report = {
        "motion": {
            "intermediate": [
                {"fraction": i / 120, "bodies": {"shaft": [0.024, 1e-30, -i / 120]}}
                for i in range(120)
            ]
        },
        "validation": {"warning": 'quoted: "position"\nφ'},
    }
    output = tmp_path / "result.json"
    write_synthesis_report(output, report)
    text = output.read_text(encoding="utf-8")
    lines = text.splitlines()

    assert json.loads(text) == report
    assert len(lines) > 1
    assert max(map(len, lines)) <= 512
    assert len(text) < len(json.dumps(report))
