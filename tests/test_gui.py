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
from typer.testing import CliRunner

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
    pytest.importorskip(
        "PySide6.QtWidgets", reason="Qt needs system graphics libraries (on Linux: libegl1)"
    )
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
            run_id=run_dir.name, status="running", cost=0.014, token_usage={"total_tokens": 408}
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
    assert window.model.text() == "configured"
    window.model.setText("custom-model")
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
    assert window.tokens.text() == "408" and window.cost.text() == "$0.014"
    assert received == {
        "prompt": prompt,
        "provider": "gemini",
        "model": "custom-model",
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


@pytest.mark.parametrize("edit_mode", [False, True], ids=["new-object", "revision"])
def test_desktop_generates_from_the_selected_completed_run_only_in_edit_mode(
    window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edit_mode: bool
) -> None:
    for name in ("aaa-editable", "bbb-artifact-only"):
        run_dir = tmp_path / name
        artifact = run_dir / "result" / "object.usdz"
        artifact.parent.mkdir(parents=True)
        artifact.touch()
        Record(run_id=name, status="success", result="result/object.usdz").save(
            run_dir / "record.json"
        )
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


def test_gui_cli_entry_uses_existing_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip(
        "PySide6.QtWidgets", reason="Qt needs system graphics libraries (on Linux: libegl1)"
    )
    from articraft import gui

    settings = Settings()
    calls = []
    monkeypatch.setattr(app, "get_settings", lambda: settings)
    monkeypatch.setattr(
        gui, "run_gui", lambda configured, **kwargs: calls.append((configured, kwargs)) or 0
    )
    result = CliRunner().invoke(app.cli, ["gui", "--output-dir", str(tmp_path)])
    assert result.exit_code == 0
    assert calls == [(settings, {"output_dir": tmp_path})]
    assert app._app_args(["gui"]) == ["gui"]
    assert app._app_args(["a hinge"]) == ["generate", "a hinge"]


def test_verdict_panel_shows_the_selected_runs_verdict(window: MainWindow, tmp_path: Path) -> None:
    runs = tmp_path  # the window fixture lists runs from tmp_path
    records = {
        "20261201-100000-pass": Record(status="success", needs_review=False, model="gpt-6-luna"),
        "20261201-100100-review": Record(
            status="success",
            needs_review=True,
            review_reasons=["verifier diagnostic: Cycle overlap at cycle state 4"],
        ),
        "20261201-100200-fail": Record(status="error", error="agent hit max turns limit"),
    }
    for name, record in records.items():
        record.save(runs / name / "record.json")
    window.refresh_history()

    shown = {}
    for row in range(window.history.count()):
        window.history.setCurrentRow(row)
        panel = window.verdict_panel
        name = window.history.item(row).toolTip()
        shown[name] = (panel.isVisibleTo(window), panel.badge.text(), panel.badge.property("level"))
        if name.endswith("review"):
            assert "Parts collide at 1 pose in the cycle." in panel.reasons.text()
        if name.endswith("pass"):
            assert "Model gpt-6-luna" in panel.facts.text()

    assert shown["20261201-100000-pass"] == (True, "PASS", "pass")
    assert shown["20261201-100100-review"][1:] == ("PASS – needs review", "review")  # noqa: RUF001
    assert shown["20261201-100200-fail"][1:] == ("FAIL", "fail")
    window.show_current()
    assert not window.verdict_panel.isVisibleTo(window)


def test_history_groups_runs_in_subfolders(window: MainWindow, tmp_path: Path) -> None:
    from articraft.gui_runtime import run_history

    Record(status="success", needs_review=False).save(tmp_path / "top-run" / "record.json")
    Record(status="error", error="x").save(tmp_path / "eval" / "full" / "a-run" / "record.json")
    original = tmp_path / "eval" / "check" / "b-run" / "original" / "record.json"
    Record(status="success", needs_review=False, cost=0.043, duration=329.0).save(original)
    Record(status="success", needs_review=True, recheck_of="original").save(
        tmp_path / "eval" / "check" / "b-run" / "record.json"
    )

    # A run's own subfolders (workspace, a re-check's original) are never listed.
    assert [(group, path.name) for group, path, _ in run_history(tmp_path)] == [
        ("", "top-run"),
        ("eval/check", "b-run"),
        ("eval/full", "a-run"),
    ]
    window.refresh_history()
    labels = [window.history.item(row).text() for row in range(window.history.count())]
    assert "eval / check" in labels and "eval / full" in labels

    # Selecting the re-check copy shows the original run's cost and time.
    for row in range(window.history.count()):
        if window.history.item(row).toolTip() == "b-run":
            window.history.setCurrentRow(row)
    assert window.cost.text() == "$0.043"
    assert window.elapsed.text() == "329.0s"
    assert window.verdict_panel.note.isVisibleTo(window)
    assert "Re-checked offline by the full verifier" in window.verdict_panel.note.text()


def _select(window: MainWindow, name: str) -> None:
    for row in range(window.history.count()):
        if window.history.item(row).toolTip() == name:
            window.history.setCurrentRow(row)
            return
    raise AssertionError(f"{name} is not in the run history")


def test_baseline_pass_shows_grey_unverified_badge_or_its_recheck(
    window: MainWindow, tmp_path: Path
) -> None:
    baseline = {"status": "success", "needs_review": False, "mode": "baseline"}
    Record(**baseline).save(tmp_path / "baseline" / "20261201-100000-alone" / "record.json")
    checked = tmp_path / "eval" / "baseline" / "20261201-100100-checked"
    Record(**baseline, cost=0.043).save(checked / "record.json")
    Record(
        status="success",
        needs_review=True,
        review_reasons=["numeric condition not demonstrated: no solved motion to measure"],
        recheck_of="../../baseline/20261201-100100-checked",
    ).save(tmp_path / "eval" / "check" / "fourbar-baseline" / "record.json")
    window.refresh_history()

    _select(window, "20261201-100000-alone")
    badge = window.verdict_panel.badge
    assert (badge.text(), badge.property("level")) == (
        "PASS (baseline self-check, not verified)",
        "unknown",
    )
    assert not window.verdict_panel.note.isVisibleTo(window)
    labels = [window.history.item(row).text() for row in range(window.history.count())]
    assert any(text.endswith("PASS (baseline self-check, not verified)") for text in labels)

    _select(window, "20261201-100100-checked")
    assert (badge.text(), badge.property("level")) == ("PASS – needs review", "review")  # noqa: RUF001
    note = window.verdict_panel.note.text()
    assert "Baseline run; verdict from the full re-check · re-check: " in note
    assert ">fourbar-baseline</a>" in note and "href=" in note
    assert window.cost.text() == "$0.043"


def test_failed_run_offers_its_last_attempt_in_the_usdz_viewer(
    window: MainWindow, tmp_path: Path
) -> None:
    failed = tmp_path / "20261201-100000-failed"
    Record(status="error", error="repair cap reached").save(failed / "record.json")
    for name in ("0000.usdz", "0001.usdz", "0010.usdz", "notes.usdz"):
        (failed / "result" / "usdz").mkdir(parents=True, exist_ok=True)
        (failed / "result" / "usdz" / name).write_bytes(b"")
    Record(status="error", error="no output").save(
        tmp_path / "20261201-100100-nothing" / "record.json"
    )
    window.refresh_history()

    _select(window, "20261201-100000-failed")
    assert window.viewer.isVisibleTo(window)
    assert window.viewer.text() == "Open USDZ viewer (last attempt, failed checks)"
    assert "0010.usdz is the last attempt" in window.viewer.toolTip()
    run, record = window._selection()
    assert window._viewable(run, record) == (failed / "result" / "usdz" / "0010.usdz", True)

    _select(window, "20261201-100100-nothing")
    assert not window.viewer.isVisibleTo(window)
