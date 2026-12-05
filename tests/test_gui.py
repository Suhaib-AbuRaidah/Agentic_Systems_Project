from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from articraft import api, app
from articraft.agent import events
from articraft.agent.record import Record, append_conversation
from articraft.settings import Settings

if TYPE_CHECKING:
    from articraft.gui import MainWindow


def _wait(check: Callable[[], bool]) -> None:
    from PySide6.QtWidgets import QApplication

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        QApplication.processEvents()
        if check():
            return
        time.sleep(0.01)
    raise AssertionError("Timed out waiting for the desktop app")


@pytest.fixture
def window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[MainWindow]:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from articraft.gui import MainWindow

    qt = QApplication.instance() or QApplication([])
    widget = MainWindow(Settings(output_dir=tmp_path, provider="gemini", gemini_model="configured"))
    widget.show()
    try:
        yield widget
    finally:
        widget.close()
        _wait(lambda: widget._worker is None)
        qt.processEvents()


def test_desktop_uses_generation_events_and_replays_saved_artifacts(
    window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from articraft.gui_runtime import viewer_command

    release = threading.Event()
    received: dict[str, Any] = {}
    run_dir = tmp_path / "20261129-180000-build-a-linkage"
    reference = tmp_path / "reference.png"
    reference.touch()
    artifact = run_dir / "result" / "0000.FCStd"
    prompt = "Build a linkage"

    async def generate(prompt: str, **options: Any) -> api.GenerationResult:
        emit = options.pop("on_event")
        received.update(prompt=prompt, **options)
        record = Record(
            run_id=run_dir.name,
            status="running",
            cost=0.00000142,
            token_usage={"total_tokens": 408},
        )
        record.save(run_dir / "record.json")
        source = run_dir / "workspace" / "main.py"
        source.parent.mkdir()
        source.touch()
        artifact.parent.mkdir()
        (artifact.parent / ".compile-progress.json").write_text(
            json.dumps({"current_phase": "checking motion"})
        )
        emit(events.RunStarted(run_dir.name, "custom-model", prompt))
        emit(events.TurnStarted(1))
        emit(events.AssistantMessage(1, "I will build the linkage."))
        emit(events.ToolStarted("compile1", "compile", "{}"))
        while not release.is_set():
            await asyncio.sleep(0.01)
        artifact.touch()
        record.status = "success"
        record.result = artifact.relative_to(run_dir).as_posix()
        record.save(run_dir / "record.json")
        conversation = run_dir / "conversation.jsonl"
        append_conversation(conversation, {"role": "system", "content": "internal instructions"})
        append_conversation(conversation, {"role": "user", "content": prompt})
        append_conversation(
            conversation,
            {
                "role": "assistant",
                "content": "I will build the linkage.",
                "tool_calls": [{"id": "compile1", "name": "compile", "arguments": "{}"}],
            },
        )
        append_conversation(
            conversation,
            {
                "type": "function_call_output",
                "call_id": "compile1",
                "output": json.dumps(
                    {"result": {"status": "success", "compile_signals": "All joints validated"}}
                ),
            },
        )
        emit(
            events.ToolFinished(
                "compile1",
                "compile",
                {
                    "result": {
                        "status": "success",
                        "compile_report": {"signals_text": "All joints validated"},
                        "stderr": "Full compiler log",
                    }
                },
                0.1,
            )
        )
        emit(
            events.RunFinished(
                "success",
                str(run_dir),
                record.result,
                duration=0.5,
                cost=record.cost,
                token_usage=record.token_usage,
            )
        )
        return api.GenerationResult(
            "success",
            run_dir,
            artifact,
            run_dir.name,
            cost=record.cost,
            token_usage=record.token_usage,
        )

    monkeypatch.setattr(api, "generate_async", generate)
    assert window.edit_object.text() == "Edit object"
    assert not window.edit_object.isEnabled()
    window.edit_object.click()
    assert not window.edit_object.isChecked()
    assert window.model.currentText() == "configured"
    window.model.setEditText("custom-model")
    window.format.setCurrentIndex(window.format.findData("fcstd"))
    window.prompt.setPlainText(prompt)
    window._set_image(reference)
    window.generate.click()
    _wait(
        lambda: (
            "compile1" in window.live.tools
            and window.live.tools["compile1"].phase.text() == "checking motion"
        )
    )
    assert window.cancel.isEnabled()
    assert not window.edit_object.isEnabled()
    assert window.tokens.text() == "408" and window.cost.text() == "$0.00000142"
    assert received == {
        "prompt": prompt,
        "provider": "gemini",
        "model": "custom-model",
        "effort": None,
        "artifact_format": "fcstd",
        "output_dir": tmp_path,
        "image": reference,
        "source_run": None,
    }
    release.set()
    _wait(lambda: window._worker is None)
    assert window.elapsed.text() == "0.5s"
    assert window.viewer.text() == "Open Chrono viewer"
    assert window.edit_object.isEnabled()
    window.edit_object.click()
    assert window.generate.text() == "Generate revision"
    assert not window.prompt.toPlainText()
    card = window.live.tools["compile1"]
    assert "Passed" in card.button.text()
    card.button.click()
    assert card.log is not None and "Full compiler log" in card.log.toPlainText()

    window.history.setCurrentRow(0)
    _wait(lambda: "compile1" in window.replay.tools)
    assert window.edit_object.isEnabled() and not window.edit_object.isChecked()
    history_card = window.replay.tools["compile1"]
    history_card.button.click()
    assert history_card.log is not None and "All joints validated" in history_card.log.toPlainText()
    assert window.artifact_name.text() == artifact.name
    program, args = viewer_command(run_dir, artifact)
    assert program == sys.executable
    assert args[-1] == str(artifact) and Path(args[-2]).name == "view.py"
    _, args = viewer_command(run_dir, artifact.with_suffix(".usdz"))
    assert args == ["-u", "-m", "articraft.app", "view", str(run_dir)]


@pytest.mark.parametrize(
    ("model", "provider", "effort"),
    [
        ("gpt-6-luna", "openai", "low"),
        ("gpt-6.2-sol", "openai", "medium"),
        ("claude-opus-5-5", "anthropic", "high"),
    ],
)
def test_desktop_model_preset_selects_provider_and_sends_effort(
    window: MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    provider: str,
    effort: str,
) -> None:
    received: dict[str, Any] = {}

    async def generate(prompt: str, **options: Any) -> api.GenerationResult:
        received.update(options)
        return api.GenerationResult("success", tmp_path / "example", None)

    monkeypatch.setattr(api, "generate_async", generate)
    assert not window.effort.isEnabled()
    preset = window.model.findText(model)
    assert preset >= 0
    window.model.setCurrentIndex(preset)
    window.model.activated.emit(preset)
    assert window.provider.currentData() == provider
    assert window.effort.isEnabled()
    assert [window.effort.itemData(i) for i in range(window.effort.count())] == [
        "low",
        "medium",
        "high",
    ]
    window.effort.setCurrentIndex(window.effort.findData(effort))
    window.prompt.setPlainText("Build a hinge")
    window.generate.click()
    _wait(lambda: window._worker is None)
    assert received["provider"] == provider
    assert received["model"] == model
    assert received["effort"] == effort


@pytest.mark.parametrize(
    ("edit_mode", "source_status"),
    [(False, "success"), (True, "success"), (True, "error")],
    ids=["new-object", "revise-success", "revise-failure"],
)
def test_desktop_generates_from_the_selected_run_only_in_edit_mode(
    window: MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    edit_mode: bool,
    source_status: str,
) -> None:
    for name, status in (("aaa-editable", source_status), ("bbb-artifact-only", "success")):
        run_dir = tmp_path / name
        record = Record(run_id=name, status=status)
        if status == "success":
            artifact = run_dir / "result" / "object.usdz"
            artifact.parent.mkdir(parents=True)
            artifact.touch()
            record.result = artifact.relative_to(run_dir).as_posix()
        record.save(run_dir / "record.json")
    source = tmp_path / "aaa-editable"
    (source / "workspace").mkdir()
    (source / "workspace" / "main.py").touch()
    received = []
    release = threading.Event()

    async def generate(prompt: str, **options: Any) -> api.GenerationResult:
        received.append((prompt, options["source_run"]))
        while not release.is_set():
            await asyncio.sleep(0.01)
        revision = tmp_path / "revision"
        return api.GenerationResult("error", revision, None, revision.name, error="Test failure")

    monkeypatch.setattr(api, "generate_async", generate)
    window.refresh_history()
    window.history.setCurrentRow(0)
    assert not window.edit_object.isEnabled()
    window.history.setCurrentRow(1)
    assert window.edit_object.isEnabled()
    window.prompt.setPlainText("Shorten the base")
    if edit_mode:
        window.edit_object.click()
    assert window.edit_object.isChecked() == edit_mode
    window.generate.click()
    try:
        _wait(lambda: bool(received))
        assert received == [("Shorten the base", source if edit_mode else None)]
        assert not window.edit_object.isEnabled()
    finally:
        release.set()
    _wait(lambda: window._worker is None)
    assert not window.edit_object.isEnabled()
    assert window.generate.text() == "Generate"


def test_desktop_cancel_waits_for_cleanup_without_blocking(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    waiting, cleanup, release = (threading.Event() for _ in range(3))

    async def generate(*args: Any, **kwargs: Any) -> api.GenerationResult:
        waiting.set()
        try:
            await asyncio.Future()
        finally:
            cleanup.set()
            while not release.is_set():
                await asyncio.sleep(0.01)
        raise AssertionError("generation should be cancelled")

    monkeypatch.setattr(api, "generate_async", generate)
    window.prompt.setPlainText("A hinged box")
    window.generate.click()
    _wait(waiting.is_set)
    window.cancel.click()
    try:
        _wait(cleanup.is_set)
        assert window.status.text().startswith("Cancelling")
        assert not window.generate.isEnabled()
        window.sidebar.hide()
        assert not window.sidebar.isVisible()
    finally:
        release.set()
    _wait(lambda: window._worker is None)
    assert window.status.text() == "Generation cancelled"
    assert window.generate.isEnabled()


@pytest.mark.parametrize("command", ["gui", "--gui"])
def test_gui_cli_entry_uses_existing_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    from articraft import gui

    settings = Settings()
    calls = []
    monkeypatch.setattr(app, "get_settings", lambda: settings)
    monkeypatch.setattr(
        gui, "run_gui", lambda configured, **kwargs: calls.append((configured, kwargs)) or 0
    )
    monkeypatch.setattr(sys, "argv", ["mechforge", command, "--output-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        app.main()

    assert exc.value.code == 0
    assert calls == [(settings, {"output_dir": tmp_path})]
    assert app._app_args(["gui"]) == ["gui"]
    assert app._app_args(["a hinge"]) == ["generate", "a hinge"]
