"""Re-check every local eval run offline with the current verifier, without writing results.

Usage: python scripts/recheck_eval_runs.py

Recompiles the final workspace of each run listed in benchmarks/eval_results.json
and benchmarks/eval_rerun_results.json in a temporary folder, applies run_eval.py's
measurement, and prints the recorded and the current final verdict with the failing
checks. Unlike `run_eval.py check` it leaves runs/eval/check and the results files
alone. Needs the run folders under runs/ (they are not committed). No API calls.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_eval

from articraft.agent.record import verdict
from articraft.agent.workspace import LocalWorkspace

ROOT = run_eval.ROOT
BATCHES = {
    "eval": ROOT / "benchmarks" / "eval_results.json",
    "rerun": ROOT / "benchmarks" / "eval_rerun_results.json",
}


def recheck(entry: dict[str, Any], task: dict[str, Any], scratch: Path) -> dict[str, Any]:
    source = ROOT / entry["run_dir"]
    workspace = LocalWorkspace(output_dir=scratch)
    run_dir = workspace.create_run(f"{entry['task']}-{entry['config']}-{source.name[:15]}")
    shutil.copytree(
        source / "workspace",
        run_dir / "workspace",
        ignore=shutil.ignore_patterns("docs", "__pycache__"),
        dirs_exist_ok=True,
    )
    request = source / "trajectory_request.json"
    if request.is_file():
        shutil.copy2(request, run_dir / request.name)
    payload = workspace.compile_path(run_dir)
    report = payload.get("test_report") or {}
    failures: dict[str, int] = {}
    for failure in report.get("failures") or []:
        name = re.sub(r"\d+$", "<n>", str(failure["name"]))
        failures[name] = failures.get(name, 0) + 1
    reasons = list(payload.get("review_reasons") or [])
    final = "FAIL"
    if payload["status"] == "success":
        measured = run_eval._measure(run_dir, task["pass_condition"])
        if measured is None:
            reasons.append("numeric condition not demonstrated: no solved motion to measure")
        if measured is None or measured["ok"]:
            final = verdict("success", reasons)
    return {"final": final, "failures": failures, "notes": list(report.get("notes") or [])}


def main() -> int:
    tasks = json.loads(run_eval.TASKS.read_text(encoding="utf-8"))
    by_id = {task["id"]: task for task in tasks["tasks"]}
    entries = [
        (batch, entry)
        for batch, path in BATCHES.items()
        if path.is_file()
        for entry in json.loads(path.read_text(encoding="utf-8"))
        if entry.get("run_dir") and (ROOT / entry["run_dir"] / "workspace").is_dir()
    ]
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(max_workers=4) as pool:
        results = pool.map(
            lambda item: recheck(item[1], by_id[item[1]["task"]], Path(folder)), entries
        )
        for (batch, entry), result in zip(entries, results, strict=True):
            recorded = str(entry.get("final_verdict", "")).split(":")[0]
            current = result["final"].split(":")[0]
            mark = "" if recorded == current else "   <- changed"
            print(f"{batch}/{entry['task']}-{entry['config']}: {recorded} -> {current}{mark}")
            print(f"  failing checks: {result['failures'] or 'none'}")
            for note in result["notes"]:
                print(f"  note: {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
