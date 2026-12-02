"""Baseline evaluation: FULL vs BASELINE on the frozen tasks in benchmarks/tasks.json.

  uv run python scripts/run_eval.py run      # paid: one run per task per config
  uv run python scripts/run_eval.py check    # offline: re-verify every output with FULL rules
  uv run python scripts/run_eval.py report   # print the results table (markdown)

Results go to benchmarks/eval_results.json. Runs live under runs/eval/ (git-ignored);
`check` copies each run's trace into docs/traces/eval/ after a key scan.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from articraft.agent._child_process import new_process_group, stop_process_tree, track_process_tree
from articraft.agent.record import REVIEW_LABEL, Record, verdict
from articraft.agent.workspace import LocalWorkspace

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "benchmarks" / "tasks.json"
RESULTS = ROOT / "benchmarks" / "eval_results.json"
RUNS = ROOT / "runs" / "eval"
TRACES = ROOT / "docs" / "traces" / "eval"
CONFIGS = ("full", "baseline")
POLL_SECONDS = 10


def main(argv: list[str] | None = None) -> int:
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="FULL vs BASELINE evaluation.")
    parser.add_argument("step", choices=("run", "check", "report"))
    step = parser.parse_args(argv).step
    tasks = json.loads(TASKS.read_text(encoding="utf-8"))
    if step == "run":
        return run_batch(tasks)
    if step == "check":
        return check_all(tasks)
    print(report(tasks, _load_results()))
    return 0


# --------------------------------------------------------------------- run --


def run_batch(tasks: dict[str, Any]) -> int:
    """Run each task once per config, FULL and BASELINE side by side, no retries."""
    shared = tasks["shared_settings"]
    budget = float(shared["batch_budget_usd"])
    limit = float(shared["time_limit_minutes_per_run"]) * 60
    results = _load_results()
    done = {(r["task"], r["config"]) for r in results}
    spent = sum(float(r.get("cost") or 0.0) for r in results)
    for task in tasks["tasks"]:
        todo = [config for config in CONFIGS if (task["id"], config) not in done]
        if not todo:
            continue
        if spent >= budget:
            print(f"batch budget reached (${spent:.4f} of ${budget:.2f}); stopping")
            break
        active = [_start(task, config, shared) for config in todo]
        while any(run["proc"].poll() is None for run in active):
            time.sleep(POLL_SECONDS)
            live = sum(_live_cost(run) for run in active)
            for run in active:
                if run["proc"].poll() is not None:
                    continue
                if spent + live > budget:
                    _stop(run, "stopped: batch budget passed")
                elif time.monotonic() - run["started"] > limit:
                    _stop(run, "stopped: 30-minute time limit")
        for run in active:
            entry = _finish(run)
            spent += float(entry.get("cost") or 0.0)
            results.append(entry)
            _save_results(results)
            print(
                f"{entry['task']:<20} {entry['config']:<9} {entry['run_status']:<8} "
                f"${entry['cost']:.4f} {entry['duration']:.0f}s {entry.get('stopped') or ''}"
            )
        if spent > budget:
            print(f"batch budget passed (${spent:.4f}); stopping")
            break
    print(f"total spend: ${spent:.4f}")
    return 0


def _start(task: dict[str, Any], config: str, shared: dict[str, Any]) -> dict[str, Any]:
    out = RUNS / config
    out.mkdir(parents=True, exist_ok=True)
    before = {path.name for path in out.iterdir() if path.is_dir()}
    env = {
        **os.environ,
        "ARTICRAFT_MODE": config,
        "ARTICRAFT_PROVIDER": shared["provider"],
        "ARTICRAFT_MODEL": shared["model"],
        "ARTICRAFT_REASONING_EFFORT": shared["reasoning_effort"],
        "ARTICRAFT_MAX_TURNS": str(shared["max_turns"]),
        "ARTICRAFT_MAX_COST_USD": str(shared["max_cost_usd_per_run"]),
        "ARTICRAFT_OUTPUT_DIR": str(out),
        "PYTHONIOENCODING": "utf-8",
    }
    log = (out / f"{task['id']}.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-c", "from articraft.app import main; main()", task["prompt"]],
        cwd=ROOT,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        **new_process_group(),
    )
    track_process_tree(proc.pid)
    print(f"started {task['id']} [{config}]")
    return {
        "task": task["id"],
        "config": config,
        "proc": proc,
        "log": log,
        "out": out,
        "before": before,
        "started": time.monotonic(),
        "stopped": "",
    }


def _run_dir(run: dict[str, Any]) -> Path | None:
    new = [p for p in run["out"].iterdir() if p.is_dir() and p.name not in run["before"]]
    return max(new, key=lambda p: p.stat().st_mtime) if new else None


def _live_cost(run: dict[str, Any]) -> float:
    run_dir = _run_dir(run)
    return Record.load(run_dir / "record.json").cost if run_dir else 0.0


def _stop(run: dict[str, Any], reason: str) -> None:
    stop_process_tree(run["proc"].pid)
    run["stopped"] = reason
    print(f"{run['task']} [{run['config']}]: {reason}")


def _finish(run: dict[str, Any]) -> dict[str, Any]:
    run["proc"].wait()
    run["log"].close()
    run_dir = _run_dir(run)
    record = Record.load(run_dir / "record.json") if run_dir else Record()
    return {
        "task": run["task"],
        "config": run["config"],
        "run_dir": str(run_dir.relative_to(ROOT).as_posix()) if run_dir else "",
        "exit_code": run["proc"].returncode,
        "stopped": run["stopped"],
        "run_status": record.status,
        "run_claimed": record.verdict if record.status in {"success", "error"} else "FAIL",
        "run_error": record.error,
        "attempts": record.attempts,
        "repair_rounds": record.repair_rounds,
        "duration": record.duration or (time.monotonic() - run["started"]),
        "cost": record.cost,
        "token_usage": record.token_usage,
    }


# ------------------------------------------------------------------- check --


def check_all(tasks: dict[str, Any]) -> int:
    """Recompile every final workspace with the FULL verifier and measure the task."""
    by_id = {task["id"]: task for task in tasks["tasks"]}
    results = _load_results()
    for entry in results:
        entry.update(_final_check(entry, by_id[entry["task"]]))
        _record_final_check(entry)
        entry["trace"] = _copy_trace(entry)
        _save_results(results)
        print(f"{entry['task']:<20} {entry['config']:<9} -> {entry['final_verdict']}")
    return 0


def _final_check(entry: dict[str, Any], task: dict[str, Any]) -> dict[str, Any]:
    if not entry["run_dir"]:
        return {"final_verdict": "FAIL", "final_reasons": ["no run folder"], "measured": None}
    source = ROOT / entry["run_dir"]
    check_root = RUNS / "check"
    target = check_root / f"{entry['task']}-{entry['config']}"
    shutil.rmtree(target, ignore_errors=True)
    workspace = LocalWorkspace(output_dir=check_root)
    run_dir = workspace.create_run(target.name)
    # Copy the agent's final files (not the SDK docs link) into a fresh run.
    shutil.copytree(
        source / "workspace",
        run_dir / "workspace",
        ignore=lambda folder, names: {"docs"} if Path(folder) == source / "workspace" else set(),
        dirs_exist_ok=True,
    )
    request = source / "trajectory_request.json"
    if request.is_file():
        shutil.copy2(request, run_dir / request.name)
    payload = workspace.compile_path(run_dir)
    status = payload["status"]
    reasons = list(payload.get("review_reasons") or [])
    if status != "success":
        error = " ".join(str(payload.get("error") or "compile failed").split())[:300]
        return {"final_verdict": "FAIL", "final_reasons": [error], "measured": None}
    measured = _measure(run_dir, task["pass_condition"])
    cond = task["pass_condition"]
    if measured is None:
        reasons.append("numeric condition not demonstrated: no solved motion to measure")
    elif not measured["ok"]:
        return {
            "final_verdict": "FAIL",
            "final_reasons": [measured["detail"], *reasons],
            "measured": measured,
        }
    else:
        reasons = [*reasons]
        measured["detail"] += f" (target {cond['target']} ± {cond['tolerance']} {cond['unit']})"
    return {
        "final_verdict": verdict(status, reasons),
        "final_reasons": reasons,
        "measured": measured,
    }


def _record_final_check(entry: dict[str, Any]) -> None:
    """Save the FULL verdict in the re-check run, so the GUI and viewer can show it."""
    run_dir = RUNS / "check" / f"{entry['task']}-{entry['config']}"
    if not (run_dir / "record.json").is_file():
        return
    record = Record.load(run_dir / "record.json")
    reasons = list(entry.get("final_reasons") or [])
    passed = str(entry.get("final_verdict", "")).startswith("PASS")
    record.status = "success" if passed else "error"
    record.needs_review = passed and bool(reasons)
    record.review_reasons = reasons if passed else []
    record.error = "" if passed else "; ".join(reasons)
    usdz = sorted((run_dir / "result" / "usdz").glob("*.usdz"))
    record.result = usdz[-1].relative_to(run_dir).as_posix() if passed and usdz else ""
    # Point back at the agent run, so cost, time and the conversation come from it.
    if entry.get("run_dir"):
        original = ROOT / entry["run_dir"]
        record.recheck_of = Path(os.path.relpath(original, run_dir)).as_posix()
    record.save(run_dir / "record.json")


def _measure(run_dir: Path, cond: dict[str, Any]) -> dict[str, Any] | None:
    """Read the task quantity from the solver result the FULL verifier just re-checked."""
    request_path = run_dir / "trajectory_request.json"
    if not request_path.is_file():
        return None
    request = json.loads(request_path.read_text(encoding="utf-8"))
    if request.get("kind") not in {"planar", "cam"}:
        return None
    result_path = run_dir / "workspace" / request["output"] / "result.json"
    if not result_path.is_file():
        return None
    result = json.loads(result_path.read_text(encoding="utf-8"))
    mechanism = result["mechanism"]
    scale_mm = {"m": 1000.0, "mm": 1.0}.get(str(mechanism.get("units", "m")), 1000.0)
    ground = next(body["id"] for body in mechanism["bodies"] if body.get("ground"))
    waypoints = list(result["motion"]["joint_coordinates"])
    samples = [*waypoints]
    samples += [
        item["joint_coordinates"]
        for item in result["motion"].get("intermediate", [])
        if isinstance(item, dict) and isinstance(item.get("joint_coordinates"), dict)
    ]

    def values(joint_id: str) -> list[float]:
        return [float(s[joint_id]) for s in samples if joint_id in s]

    def waypoint_step(joint_id: str) -> float:
        series = [float(s[joint_id]) for s in waypoints if joint_id in s]
        return max((abs(b - a) for a, b in itertools.pairwise(series)), default=0.0)

    grounded = [j for j in mechanism["joints"] if ground in (j["a"][0], j["b"][0])]
    revolute = [j["id"] for j in grounded if j["type"] == "revolute"]
    prismatic = [j["id"] for j in grounded if j["type"] == "prismatic"]
    if not revolute:
        return None
    spans = {jid: _span(values(jid)) for jid in revolute}
    driver = max(spans, key=lambda jid: spans[jid])
    # A full turn sampled without repeating its endpoint still counts: add one step.
    coverage = math.degrees(spans[driver] + waypoint_step(driver))
    if cond["unit"] == "deg":
        others = [jid for jid in revolute if jid != driver]
        if not others:
            return None
        value = math.degrees(spans[others[0]])
        joint = others[0]
    else:
        if not prismatic:
            return None
        joint = prismatic[0]
        value = _span(values(joint)) * scale_mm
    ok_value = abs(value - float(cond["target"])) <= float(cond["tolerance"])
    ok_turn = coverage >= float(cond["driver_full_rotation_deg_min"])
    detail = (
        f"measured {cond['measure'].split(' (')[0]} = {value:.2f} {cond['unit']} on joint "
        f"'{joint}'; driver '{driver}' covers {coverage:.1f} deg"
    )
    if not ok_turn:
        detail += " (not a full turn)"
    elif not ok_value:
        detail += f" (outside {cond['target']} ± {cond['tolerance']} {cond['unit']})"
    return {"ok": ok_value and ok_turn, "value": value, "coverage_deg": coverage, "detail": detail}


def _span(series: list[float]) -> float:
    """Range of a joint coordinate over the sampled motion."""
    return max(series) - min(series) if len(series) > 1 else 0.0


def _copy_trace(entry: dict[str, Any]) -> str:
    if not entry["run_dir"]:
        return ""
    source = ROOT / entry["run_dir"]
    target = TRACES / f"{entry['task']}-{entry['config']}"
    target.mkdir(parents=True, exist_ok=True)
    secret = _api_key()
    for name in ("record.json", "conversation.jsonl"):
        path = source / name
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if (secret and secret in text) or re.search(r"sk-[A-Za-z0-9_-]{16,}", text):
            raise SystemExit(f"refusing to copy {path}: it contains an API key")
        (target / name).write_text(text, encoding="utf-8")
    main_py = source / "workspace" / "main.py"
    if main_py.is_file():
        shutil.copy2(main_py, target / "main.py")
    return target.relative_to(ROOT).as_posix()


def _api_key() -> str:
    env_file = ROOT / ".env"
    if not env_file.is_file():
        return os.environ.get("OPENAI_API_KEY", "")
    for line in env_file.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("OPENAI_API_KEY="):
            return line.split("=", 1)[1].strip().strip("'\"")
    return ""


# ------------------------------------------------------------------ report --


def report(tasks: dict[str, Any], results: list[dict[str, Any]]) -> str:
    order = {task["id"]: i for i, task in enumerate(tasks["tasks"])}
    rows = sorted(results, key=lambda r: (order[r["task"]], CONFIGS.index(r["config"])))
    lines = [
        "| Task | Config | Run claimed | Final check | Reasons | Repair rounds | Duration | Cost |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        claimed = r["run_claimed"].split(":", 1)[0] + (f" ({r['stopped']})" if r["stopped"] else "")
        final = r.get("final_verdict", "not checked").split(":", 1)[0]
        reasons = "; ".join(r.get("final_reasons") or []) or "—"
        if r.get("measured"):
            reasons = r["measured"]["detail"] + ("; " + reasons if reasons != "—" else "")
        trace = (
            f" [trace]({Path(r['trace']).relative_to('docs').as_posix()}/)"
            if r.get("trace")
            else ""
        )
        lines.append(
            f"| {r['task']} | {r['config'].upper()} | {claimed} | **{final}**{trace} | "
            f"{reasons} | {r['repair_rounds']} | {r['duration']:.0f} s | ${r['cost']:.3f} |"
        )
    lines += [
        "",
        f"| Config | Final PASS | {REVIEW_LABEL} | FAIL | Total cost | Cost per passing design "
        "| Median duration |",
        "|---|---|---|---|---|---|---|",
    ]
    for config in CONFIGS:
        mine = [r for r in rows if r["config"] == config]
        finals = [r.get("final_verdict", "") for r in mine]
        passes = sum(v == "PASS" for v in finals)
        review = sum(v.startswith("PASS ") for v in finals)
        fails = len(mine) - passes - review
        cost = sum(r["cost"] for r in mine)
        per_pass = f"${cost / passes:.3f}" if passes else "no passing design"
        median = statistics.median(r["duration"] for r in mine) if mine else 0.0
        lines.append(
            f"| {config.upper()} | {passes}/{len(mine)} | {review} | {fails} | ${cost:.3f} | "
            f"{per_pass} | {median:.0f} s |"
        )
    return "\n".join(lines)


def _load_results() -> list[dict[str, Any]]:
    return json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.is_file() else []


def _save_results(results: list[dict[str, Any]]) -> None:
    clean = [
        {k: v for k, v in r.items() if k not in {"proc", "log", "out", "before"}} for r in results
    ]
    RESULTS.write_text(json.dumps(clean, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
