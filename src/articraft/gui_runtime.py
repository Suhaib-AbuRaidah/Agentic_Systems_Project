"""Generation, run records, and external viewer launch for the desktop app."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from collections.abc import Iterator, Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from articraft import api
from articraft.agent import events
from articraft.agent.record import Record, read_conversation
from articraft.agent.workspace.local import _COMPILE_PROGRESS_FILE
from articraft.compiler.result import ArtifactFormat


@dataclass(frozen=True, slots=True)
class GenerationRequest:
    prompt: str
    provider: api.Provider
    model: str | None
    artifact_format: ArtifactFormat
    output_dir: Path
    image: Path | None
    source_run: Path | None = None


class GenerationWorker(QThread):
    progress = Signal(object)
    completed = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, request: GenerationRequest) -> None:
        super().__init__()
        self.request = request
        self._cancel_requested = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._task: asyncio.Task[api.GenerationResult] | None = None

    def request_cancel(self) -> None:
        if self._cancel_requested.is_set():
            return
        self._cancel_requested.set()
        loop, task = self._loop, self._task
        if loop is not None and task is not None:
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(task.cancel)

    def run(self) -> None:
        try:
            result = asyncio.run(self._generate())
        except asyncio.CancelledError:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(str(exc) or type(exc).__name__)
        else:
            self.completed.emit(result)

    async def _generate(self) -> api.GenerationResult:
        self._loop = asyncio.get_running_loop()
        self._task = asyncio.current_task()
        request = self.request
        try:
            if self._cancel_requested.is_set():
                raise asyncio.CancelledError
            return await api.generate_async(
                request.prompt,
                provider=request.provider,
                model=request.model,
                artifact_format=request.artifact_format,
                output_dir=request.output_dir,
                image=request.image,
                source_run=request.source_run,
                on_event=self.progress.emit,
            )
        finally:
            self._task = self._loop = None


def recorded_artifact(run_dir: Path, relative: str) -> Path | None:
    if not relative:
        return None
    artifact = (run_dir / relative).resolve()
    return artifact if artifact.is_relative_to(run_dir.resolve()) and artifact.is_file() else None


def last_attempt(run_dir: Path) -> Path | None:
    """A failed run's newest numbered USDZ: the last attempt, which failed its checks."""
    attempts = [
        path for path in (run_dir / "result" / "usdz").glob("*.usdz") if path.stem.isdigit()
    ]
    return max(attempts, key=lambda path: int(path.stem), default=None)


def run_history(output_dir: Path, *, depth: int = 3) -> list[tuple[str, Path, Record]]:
    """Runs under ``output_dir`` as (folder group, run folder, record), newest first per group.

    A folder holding record.json is a run and is not searched further (so a run's
    workspace, or the original kept inside a re-check copy, is never listed).
    Any other folder is a group, e.g. "eval/full", searched up to ``depth`` levels.
    """
    history: list[tuple[str, Path, Record]] = []

    def visit(folder: Path, group: str, level: int) -> None:
        runs: list[Path] = []
        groups: list[Path] = []
        with suppress(OSError):
            for child in folder.iterdir():
                if not child.is_dir() or child.is_symlink():
                    continue
                if (child / "record.json").is_file():
                    runs.append(child)
                elif level < depth:
                    groups.append(child)
        for path in sorted(runs, reverse=True):
            with suppress(OSError, ValueError, TypeError):
                history.append((group, path, Record.load(path / "record.json")))
        for child in sorted(groups):
            visit(child, f"{group}/{child.name}" if group else child.name, level + 1)

    visit(output_dir, "", 1)
    return history


def run_updates(run_dir: Path, *, compiling: bool) -> tuple[Record | None, str]:
    record = None
    phase = ""
    with suppress(OSError, ValueError):
        record = Record.load(run_dir / "record.json")
    if compiling:
        with suppress(OSError, ValueError, AttributeError):
            progress = json.loads((run_dir / "result" / _COMPILE_PROGRESS_FILE).read_text())
            phase = str(progress.get("current_phase") or "")
    return record, phase


def history_events(run_dir: Path) -> Iterator[events.Event | str]:
    """Replay visible conversation content using the same chat widgets as live events."""
    tools: dict[str, str] = {}
    turn = 0
    shown_prompt = False
    for row in read_conversation(run_dir / "conversation.jsonl"):
        role = row.get("role")
        content = str(row.get("content") or "")
        if role == "user" and not shown_prompt and turn == 0:
            if content.startswith("<task>"):
                content = content.partition("User request:\n\n")[2]
                before, marker, _ = content.rpartition("\n\nEdit `main.py`")
                if marker:
                    content = before
            elif content.startswith("<"):
                continue
            if content.strip():
                shown_prompt = True
                images = row.get("images")
                if images and isinstance(images[0], dict) and images[0].get("path"):
                    content += f"\n\nReference image · {Path(images[0]['path']).name}"
                yield content.strip()
        elif role == "assistant":
            turn += 1
            calls = row.get("tool_calls") or []
            yield events.AssistantMessage(turn, content, calls, row.get("token_usage") or {})
            for call in calls:
                call_id, name = str(call.get("id") or ""), str(call.get("name") or "tool")
                tools[call_id] = name
                yield events.ToolStarted(call_id, name, str(call.get("arguments") or "{}"))
        elif row.get("type") == "function_call_output":
            call_id = str(row.get("call_id") or "")
            name = tools.get(call_id, "tool")
            output = row.get("output") or "{}"
            if isinstance(output, list):
                output = next(
                    (
                        item.get("text", "{}")
                        for item in output
                        if isinstance(item, Mapping) and item.get("type") == "input_text"
                    ),
                    "{}",
                )
            try:
                payload = json.loads(output)
            except (TypeError, ValueError):
                payload = {"result": str(output)}
            yield events.ToolFinished(
                call_id, name, payload if isinstance(payload, dict) else {"result": payload}
            )
        elif role == "compiler":
            yield events.ToolFinished(f"compile.{turn}", "compile", {"result": row})


def viewer_command(run_dir: Path, artifact: Path) -> tuple[str, list[str]]:
    """Use the existing external viewer for the selected artifact format."""
    if artifact.suffix.lower() == ".usdz":
        return sys.executable, ["-u", "-m", "articraft.app", "view", str(run_dir)]
    if artifact.suffix.lower() != ".fcstd":
        raise ValueError(f"No viewer for {artifact.suffix or artifact.name}")
    cwd = Path.cwd()
    for base in (Path(__file__).resolve().parents[2], cwd, *cwd.parents):
        script = base / "Project_extra_tools" / "freecad_chrono" / "view.py"
        if script.is_file():
            return sys.executable, ["-u", str(script), str(artifact)]
    raise ValueError("Open the GUI from an Articraft checkout to use the native Chrono viewer.")
