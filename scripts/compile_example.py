"""Compile an example through the real verifier, with no model and no API key.

Usage: uv run python scripts/compile_example.py examples/hinged_box [--output-dir runs]
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from articraft.agent.record import Record, verdict
from articraft.agent.workspace import LocalWorkspace


def main(argv: list[str] | None = None) -> int:
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(errors="replace")  # print the verdict even on a narrow code page
    parser = argparse.ArgumentParser(description="Compile an example through the verifier.")
    parser.add_argument("example", type=Path, help="folder that contains main.py")
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    args = parser.parse_args(argv)

    source = args.example / "main.py"
    if not source.is_file():
        parser.error(f"{source} does not exist")
    workspace = LocalWorkspace(output_dir=args.output_dir)
    run_dir = workspace.create_run(f"example-{args.example.resolve().name}")
    shutil.copy(source, run_dir / "workspace" / "main.py")
    payload = workspace.compile_path(run_dir)

    status = payload["status"]
    reasons = list(payload.get("review_reasons") or [])
    record = Record.load(run_dir / "record.json")
    record.status = status
    record.needs_review = bool(reasons) and status == "success"
    record.review_reasons = reasons
    artifact = Path(str(payload.get("artifact") or ""))
    if status == "success":
        record.result = artifact.resolve().relative_to(run_dir.resolve()).as_posix()
    record.error = payload["error"]
    record.save(run_dir / "record.json")

    print(f"verdict: {verdict(status, reasons)}")
    print(f"run: {run_dir}")
    if status == "success":
        print(f"artifact: {record.result}")
        print(f"view it: uv run articraft view {run_dir}")
    else:
        print(payload["error"], file=sys.stderr)
    return 0 if status == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
