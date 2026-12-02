"""Recompile a run's last workspace and compare its feedback with and without the merge.

Usage: python scripts/recompile_feedback.py <run dir> <compile number>

For a run whose final workspace is exactly the given compile (it stopped right after
it), this recompiles that workspace offline and renders the compile feedback twice:
with merge_repeated_signals switched off and with the current merge. The unmerged
text must match the feedback recorded in the run's conversation byte for byte
before the sizes are trusted. Use rerender_compile_feedback.py instead when only
the trace is left. No API calls.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rerender_compile_feedback import compile_outputs

from articraft.agent.workspace import LocalWorkspace
from articraft.compiler import feedback


def main() -> int:
    run, number = Path(sys.argv[1]), int(sys.argv[2])
    recorded = compile_outputs(run / "conversation.jsonl")[number - 1]
    with tempfile.TemporaryDirectory() as folder:
        workspace = LocalWorkspace(output_dir=Path(folder))
        copy = workspace.create_run("recompile")
        shutil.copytree(
            run / "workspace",
            copy / "workspace",
            ignore=shutil.ignore_patterns("docs", "__pycache__"),
            dirs_exist_ok=True,
        )
        if (run / "trajectory_request.json").is_file():
            shutil.copy2(run / "trajectory_request.json", copy / "trajectory_request.json")
        report = workspace.compile_path(copy)["compile_report"]
    streak = number if report["status"] != "success" else 0
    with mock.patch.object(feedback, "merge_repeated_signals", lambda signals: signals):
        before = feedback.render_compile_report(report, failure_streak=streak)["signals_text"]
    if before != recorded:
        raise SystemExit("the unmerged recompile does not match the recorded feedback")
    after = feedback.render_compile_report(report, failure_streak=streak)["signals_text"]
    for label, text in (("before", before), ("after", after)):
        size = len(text.encode("utf-8"))
        print(f"{label}: {size:,} bytes, ~{size // 4:,} tokens")
    print(after)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
