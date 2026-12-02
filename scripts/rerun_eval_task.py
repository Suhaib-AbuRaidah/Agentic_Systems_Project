"""Rerun one frozen eval task in one config, with the same settings and final check.

Usage: python scripts/rerun_eval_task.py <task id> <full|baseline> [label]

Uses run_eval.py's own start, finish and final-check steps, but writes to
runs/eval_<label>/ and docs/traces/eval_<label>/ (label defaults to "rerun") and
appends to benchmarks/eval_rerun_results.json, so the original batch, earlier
reruns, their results and their traces stay untouched. A task from
benchmarks/variant_tasks.json appends to benchmarks/variant_results.json instead. Paid: one run,
capped at the task file's max_cost_usd_per_run and time_limit_minutes_per_run.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_eval

BENCHMARKS = run_eval.ROOT / "benchmarks"
# Task file -> results file.
TASK_FILES = {
    run_eval.TASKS: BENCHMARKS / "eval_rerun_results.json",
    BENCHMARKS / "variant_tasks.json": BENCHMARKS / "variant_results.json",
}


def main() -> int:
    task_id, config = sys.argv[1], sys.argv[2]
    label = sys.argv[3] if len(sys.argv) > 3 else "rerun"
    run_eval.RUNS = run_eval.ROOT / "runs" / f"eval_{label}"
    run_eval.TRACES = run_eval.ROOT / "docs" / "traces" / f"eval_{label}"
    if (run_eval.TRACES / f"{task_id}-{config}").exists():
        raise SystemExit(f"{run_eval.TRACES / f'{task_id}-{config}'} exists; pick a new label")
    if config not in run_eval.CONFIGS:
        raise SystemExit(f"config must be one of {run_eval.CONFIGS}")
    for path in TASK_FILES:
        tasks = json.loads(path.read_text(encoding="utf-8"))
        task = next((task for task in tasks["tasks"] if task["id"] == task_id), None)
        if task is not None:
            break
    else:
        raise SystemExit(f"no task {task_id!r} in {[path.name for path in TASK_FILES]}")
    results_path = TASK_FILES[path]
    shared = tasks["shared_settings"]
    limit = float(shared["time_limit_minutes_per_run"]) * 60
    run = run_eval._start(task, config, shared)
    while run["proc"].poll() is None:
        time.sleep(run_eval.POLL_SECONDS)
        if time.monotonic() - run["started"] > limit:
            run_eval._stop(run, "stopped: time limit")
    entry = run_eval._finish(run)
    entry.update(run_eval._final_check(entry, task))
    run_eval._record_final_check(entry)
    entry["trace"] = run_eval._copy_trace(entry)
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.is_file() else []
    results.append(entry)
    results_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(entry, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
