"""ARTICRAFT_MODE=baseline really turns off the parts the evaluation compares.

Baseline is the same agent without synthesis tools, the cycle collision check,
needs_review, and the repair cap. The cost cap and turn limit stay the same.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from harness import (
    GOOD_MAIN_PY,
    ModelQuery,
    Response,
    WarmEnvironment,
    calls,
    run,
    run_scenario,
    text,
    tool_call,
)
from test_agent_scenarios import BROKEN_NO_RUN_TESTS, OVERLAP_ALLOWED_MAIN
from test_planar_synthesis import MAIN, task_spec

from articraft.agent.tools import SYNTHESIS_TOOLS, ToolContext, get
from articraft.agent.workspace.local import LocalWorkspace
from articraft.settings import Settings


def test_mode_setting_defaults_to_full_and_reads_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ARTICRAFT_MODE", raising=False)
    assert Settings().mode == "full"  # pyright: ignore[reportCallIssue]
    monkeypatch.setenv("ARTICRAFT_MODE", "baseline")
    assert Settings().mode == "baseline"  # pyright: ignore[reportCallIssue]


@pytest.mark.parametrize("baseline", [False, True])
def test_baseline_hides_synthesis_tools_and_prompt(tmp_path: Path, baseline: bool) -> None:
    seen: list[ModelQuery] = []

    def look(query: ModelQuery) -> Response:
        seen.append(query)
        return calls(tool_call("write", {"path": "main.py", "content": GOOD_MAIN_PY}))

    run_scenario(
        "a box",
        [look, calls(tool_call("compile")), text("done")],
        env=WarmEnvironment(output_dir=tmp_path),
        max_turns=4,
        baseline=baseline,
    )

    names = {str(tool["name"]) for tool in seen[0].tools}
    system = str(seen[0].messages[0]["content"])
    assert "<synthesis_prompt>" not in system
    if baseline:
        assert not names & SYNTHESIS_TOOLS
        assert "synthesize_planar_mechanism" not in system
    else:
        assert names >= SYNTHESIS_TOOLS
        assert "synthesize_planar_mechanism" in system


def test_baseline_has_no_repair_cap(tmp_path: Path) -> None:
    failing = [calls(tool_call("compile")) for _ in range(5)]
    artifacts = run_scenario(
        "a box",
        [
            calls(tool_call("write", {"path": "main.py", "content": BROKEN_NO_RUN_TESTS})),
            *failing,
            calls(tool_call("write", {"path": "main.py", "content": GOOD_MAIN_PY})),
            calls(tool_call("compile")),
            text("done"),
        ],
        env=WarmEnvironment(output_dir=tmp_path),
        max_turns=12,
        max_repair_rounds=3,
        baseline=True,
    )

    # Five failed compiles in a row would stop a full-mode run; baseline keeps going.
    assert artifacts.record.status == "success"
    assert artifacts.record.repair_rounds == 5


def test_baseline_never_flags_a_run_for_review(tmp_path: Path) -> None:
    artifacts = run_scenario(
        "a press-fit pin",
        [
            calls(tool_call("write", {"path": "main.py", "content": OVERLAP_ALLOWED_MAIN})),
            calls(tool_call("compile")),
            text("done"),
        ],
        env=WarmEnvironment(output_dir=tmp_path),
        max_turns=4,
        baseline=True,
    )

    assert artifacts.record.status == "success"
    assert artifacts.record.needs_review is False
    assert artifacts.record.review_reasons == []


def test_baseline_verifier_skips_the_cycle_collision_check(tmp_path: Path) -> None:
    """Same planar build, compiled by real worker processes in both modes."""
    payloads = {}
    for mode in ("full", "baseline"):
        env = LocalWorkspace(output_dir=tmp_path / mode, baseline=mode == "baseline")
        run_dir = env.create_run("planar")
        workspace = run_dir / "workspace"
        task = workspace / "planar_task.json"
        task.write_text(json.dumps(task_spec(driver_only=True)))
        feedback = run(
            get("synthesize_planar_mechanism").run(
                ToolContext(env, run_dir, workspace), {"task_path": task.name}
            )
        )
        assert feedback["status"] == "success", feedback
        main = MAIN.format(result_path=feedback["result_path"], targets="[]")
        (workspace / "main.py").write_text(main)
        payloads[mode] = env.compile_path(run_dir)

    full, baseline = payloads["full"], payloads["baseline"]
    assert full["status"] == baseline["status"] == "success"
    assert any("Cycle overlap" in check for check in full["test_report"]["checks"])
    assert not any("Cycle overlap" in check for check in baseline["test_report"]["checks"])
    assert full["review_reasons"] == []
    assert "review_reasons" not in baseline
