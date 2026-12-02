"""Verdict regression gate: re-check every committed run and compare verdicts.

Each run under docs/demo_runs/ that ships its 3D files (a workspace plus result/
exports) is recompiled offline, with no API calls, by the current FULL verifier.
Its verdict, review reasons and failing checks must match
tests/fixtures/expected_verdicts.json. The trace folders under docs/traces/eval*/
hold only main.py, without the solver outputs a recompile needs, so they are not
listed.

A change to the verifier that is meant to change a verdict must update the
fixture in the same pull request and explain why in its description:

    uv run python tests/test_verdict_regression.py --write
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from articraft.agent.record import REVIEW_LABEL
from articraft.agent.workspace import LocalWorkspace

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = ROOT / "tests" / "fixtures" / "expected_verdicts.json"
VERIFIER = "FULL verifier (ARTICRAFT_MODE=full), offline compile, auto artifact format"
FIELDS = (
    "reasons: the review reasons of a passing run. failures: the failing checks of a run, "
    "counted by name, with a trailing pose index written as <n>."
)
_POSE_SUFFIX = re.compile(r"^(.*?)\d+$")


def committed_runs() -> list[str]:
    """Run folders with a workspace and 3D exports, as repo-relative paths."""
    runs = sorted(
        path.parent
        for path in (ROOT / "docs" / "demo_runs").rglob("record.json")
        if (path.parent / "workspace" / "main.py").is_file()
        and any((path.parent / "result").glob("*/*.usdz"))
    )
    return [run.relative_to(ROOT).as_posix() for run in runs]


def recheck(run: str, scratch: Path) -> dict[str, Any]:
    """Recompile one committed run's final workspace and summarise the verdict."""
    source = ROOT / run
    workspace = LocalWorkspace(output_dir=scratch)
    run_dir = workspace.create_run(re.sub(r"[^A-Za-z0-9_-]", "-", run))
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
        name = _POSE_SUFFIX.sub(r"\1<n>", str(failure["name"]))
        failures[name] = failures.get(name, 0) + 1
    passed = payload["status"] == "success"
    reasons = list(payload.get("review_reasons") or []) if passed else []
    return {
        "verdict": (REVIEW_LABEL if reasons else "PASS") if passed else "FAIL",
        "reasons": reasons,
        "failures": dict(sorted(failures.items())),
        "error": "" if passed else str(payload.get("error") or ""),
    }


def _compared(result: dict[str, Any]) -> dict[str, Any]:
    """The fields the fixture pins; the compile error only explains a mismatch."""
    return {key: result[key] for key in ("verdict", "reasons", "failures")}


def recheck_all(scratch: Path) -> dict[str, dict[str, Any]]:
    """Re-check every committed run. Each compile is its own process, so run them side by side."""
    runs = committed_runs()
    with ThreadPoolExecutor(max_workers=len(runs)) as pool:
        results = pool.map(lambda run: recheck(run, scratch), runs)
        return dict(zip(runs, results, strict=True))


def _expected() -> dict[str, Any]:
    return json.loads(EXPECTED.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def rechecked(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, Any]]:
    return recheck_all(tmp_path_factory.mktemp("verdict_gate"))


def test_the_fixture_lists_every_committed_run() -> None:
    assert sorted(_expected()["runs"]) == committed_runs()


@pytest.mark.parametrize("run", committed_runs())
def test_verdict_is_unchanged(run: str, rechecked: dict[str, dict[str, Any]]) -> None:
    error = rechecked[run]["error"]
    assert _compared(rechecked[run]) == _expected()["runs"][run], (
        f"{run}: the verifier's verdict changed. If this is intended, regenerate "
        "tests/fixtures/expected_verdicts.json and explain the change in the PR."
        + (f" Compile error: {error[:300]}" if error else "")
    )


@pytest.mark.parametrize("run", committed_runs())
def test_committed_solver_tasks_match_their_digests(run: str) -> None:
    """A solver result records a SHA-256 of its task file; the committed bytes must match.

    Line-ending conversion on checkout (core.autocrlf) changes the task file's bytes
    on one platform and not the other; .gitattributes keeps docs/demo_runs exact.
    """
    request_path = ROOT / run / "trajectory_request.json"
    if not request_path.is_file():
        pytest.skip("no solver request in this run")
    request = json.loads(request_path.read_text(encoding="utf-8"))
    workspace = ROOT / run / "workspace"
    result = json.loads((workspace / request["output"] / "result.json").read_text("utf-8"))
    task_bytes = (workspace / request["task"]).read_bytes()
    assert hashlib.sha256(task_bytes).hexdigest() == result["task_digest"], (
        f"{run}: {request['task']} no longer matches the digest its solver recorded. "
        "Were its line endings converted? docs/demo_runs must stay byte-exact (-text)."
    )


def write(scratch: Path) -> None:
    runs = {run: _compared(result) for run, result in recheck_all(scratch).items()}
    EXPECTED.parent.mkdir(parents=True, exist_ok=True)
    payload = {"verifier": VERIFIER, "fields": FIELDS, "runs": runs}
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    EXPECTED.write_text(text + "\n", encoding="utf-8")
    for run, result in runs.items():
        print(f"{run}: {result['verdict']} {result['reasons']} {result['failures']}")


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        raise SystemExit("usage: python tests/test_verdict_regression.py --write")
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        write(Path(folder))
