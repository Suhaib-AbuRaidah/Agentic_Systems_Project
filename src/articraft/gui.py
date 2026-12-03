"""Articraft's desktop generation workbench."""

from __future__ import annotations

import sys
import time
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from typing import cast, get_args

from PySide6.QtCore import QProcess, QSignalBlocker, Qt, QTimer, QUrl
from PySide6.QtGui import QCloseEvent, QDesktopServices, QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from articraft import api
from articraft.agent import events
from articraft.agent.record import Record
from articraft.compiler.result import ArtifactFormat
from articraft.gui_components import STYLE, ComboBox, Transcript, icon, icon_button, label
from articraft.gui_runtime import (
    GenerationRequest,
    GenerationWorker,
    history_events,
    recorded_artifact,
    run_history,
    run_updates,
    viewer_command,
)
from articraft.settings import Settings

_APP_TITLE = "MechForge"
_PROVIDER_LABELS = {
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "gemini": "Gemini",
    "openrouter": "OpenRouter",
    "deepseek": "DeepSeek",
}
_MODEL_PRESETS = {
    "gpt-6-luna": "openai",
    "gpt-6.2-sol": "openai",
    "claude-opus-5-5": "anthropic",
}
_EFFORT_LEVELS = ("low", "medium", "high")
_PROVIDER_EFFORTS = {
    "openai": _EFFORT_LEVELS,
    "anthropic": _EFFORT_LEVELS,
    "deepseek": ("low", "high"),
}


def _run_label(run_dir: Path, record: Record) -> str:
    date, clock, slug = [*run_dir.name.split("-", 2), "", ""][:3]
    try:
        stamp = datetime.strptime(date + clock, "%Y%m%d%H%M%S").strftime("%b %d · %H:%M")
    except ValueError:
        slug, stamp = run_dir.name, ""
    name = slug.replace("-", " ").capitalize() or run_dir.name
    status = "Cancelled" if record.error == "generation cancelled" else record.status.capitalize()
    return f"{name}\n{stamp + '  ·  ' if stamp else ''}{status}"


class MainWindow(QMainWindow):
    def __init__(self, settings: Settings, *, output_dir: Path | None = None) -> None:
        super().__init__()
        self.output_dir = (output_dir or settings.output_dir).expanduser().resolve()
        provider_settings = {
            provider: api._resolved_settings(settings, provider=provider)
            for provider in get_args(api.Provider)
        }
        self.models = {
            provider: config.selected_model for provider, config in provider_settings.items()
        }
        self.efforts = {
            provider: config.selected_reasoning_effort
            for provider, config in provider_settings.items()
        }
        self.setWindowTitle(_APP_TITLE)
        self.setMinimumSize(760, 590)
        self.resize(1180, 810)
        self._worker: GenerationWorker | None = None
        self._close_when_done = False
        self._image: Path | None = None
        self._live_path: Path | None = None
        self._live_record = Record()
        self._history_path: Path | None = None
        self._history_record = Record()
        self._active_compile: str | None = None
        self._started: float | None = None
        self._duration: float | None = None
        self._status = "Ready"
        self._last_prompt = ""
        self._viewers: dict[Path, QProcess] = {}

        root = QSplitter(Qt.Orientation.Horizontal)
        root.setObjectName("workbench")
        root.setChildrenCollapsible(False)
        root.setHandleWidth(3)
        self.setCentralWidget(root)
        self.sidebar = QWidget()
        self.sidebar.setObjectName("history")
        self.sidebar.setMinimumWidth(205)
        navigation = QVBoxLayout(self.sidebar)
        navigation.setContentsMargins(15, 18, 15, 16)
        navigation.setSpacing(12)
        history_header = QHBoxLayout()
        history_header.addWidget(label("Run history", "heading"), 1)
        refresh = icon_button("refresh", "Refresh run history")
        refresh.clicked.connect(self.refresh_history)
        history_header.addWidget(refresh)
        navigation.addLayout(history_header)
        self.current = QPushButton("New generation")
        self.current.clicked.connect(self.show_current)
        navigation.addWidget(self.current)
        self.history = QListWidget()
        self.history.setAccessibleName("Previous runs")
        self.history.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.history.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.history.currentItemChanged.connect(self._open_history)
        navigation.addWidget(self.history, 1)
        self.history_empty = label("No runs yet", "muted")
        navigation.addWidget(self.history_empty)
        root.addWidget(self.sidebar)

        workbench = QWidget()
        main = QVBoxLayout(workbench)
        main.setContentsMargins(0, 0, 0, 0)
        main.setSpacing(0)
        root.addWidget(workbench)
        root.setStretchFactor(0, 0)
        root.setStretchFactor(1, 1)
        root.setSizes([250, 930])

        header = QWidget()
        header.setObjectName("runHeader")
        top = QHBoxLayout(header)
        top.setContentsMargins(20, 15, 22, 15)
        toggle = icon_button("sidebar", "Show or hide run history")
        toggle.clicked.connect(lambda: self.sidebar.setHidden(self.sidebar.isVisible()))
        top.addWidget(toggle, alignment=Qt.AlignmentFlag.AlignTop)
        heading = QVBoxLayout()
        heading.setSpacing(2)
        heading.addWidget(label(_APP_TITLE, "title"))
        self.status = label("Ready", "status", wrap=True)
        self.status.setAccessibleName("Generation status")
        heading.addWidget(self.status)
        top.addLayout(heading, 1)
        self.edit_object = QPushButton("Edit object")
        self.edit_object.setObjectName("editObject")
        self.edit_object.setCheckable(True)
        self.edit_object.setEnabled(False)
        self.edit_object.setToolTip("Select a completed object with saved source to edit")
        self.edit_object.toggled.connect(self._toggle_edit_object)
        top.addWidget(self.edit_object)
        self.tokens = self._metric(top, "Tokens")
        self.cost = self._metric(top, "Cost")
        self.cost.setToolTip(
            "Running model cost in USD, based on provider-reported charges or published token rates."
        )
        self.elapsed = self._metric(top, "Elapsed")
        main.addWidget(header)

        panes = QSplitter(Qt.Orientation.Vertical)
        panes.setChildrenCollapsible(False)
        panes.setHandleWidth(3)
        main.addWidget(panes, 1)
        self.chat = QStackedWidget()
        self.live = Transcript()
        self.replay = Transcript()
        self.replay.follow = False
        self.chat.addWidget(self.live)
        self.chat.addWidget(self.replay)
        self.live.append(label("Start a generation to see its progress here.", "muted", wrap=True))
        panes.addWidget(self.chat)
        self._build_composer(panes, settings)
        panes.setStretchFactor(0, 1)
        panes.setStretchFactor(1, 0)
        panes.setSizes([525, 220])

        self.timer = QTimer(self)
        self.timer.setInterval(350)
        self.timer.timeout.connect(self._poll)
        self.refresh_history()
        self._refresh()

    @staticmethod
    def _metric(row: QHBoxLayout, name: str) -> QLabel:
        column = QVBoxLayout()
        column.setContentsMargins(13, 0, 0, 0)
        column.setSpacing(2)
        column.addWidget(label(name, "caption"))
        value = label("—", "value")
        value.setAccessibleName(name)
        column.addWidget(value)
        row.addLayout(column)
        return value

    def _build_composer(self, panes: QSplitter, settings: Settings) -> None:
        composer = QWidget()
        composer.setObjectName("composer")
        layout = QVBoxLayout(composer)
        layout.setContentsMargins(22, 14, 22, 15)
        layout.setSpacing(9)
        self.artifact_row = QWidget()
        self.artifact_row.setObjectName("artifact")
        artifact_layout = QHBoxLayout(self.artifact_row)
        artifact_layout.setContentsMargins(9, 5, 7, 5)
        self.artifact_name = label("", "muted")
        artifact_layout.addWidget(self.artifact_name, 1)
        self.folder = QPushButton("Run folder")
        self.folder.setIcon(icon("folder"))
        self.folder.setToolTip("Open the run and its artifacts in the file manager")
        self.folder.clicked.connect(self._open_folder)
        artifact_layout.addWidget(self.folder)
        self.viewer = QPushButton("Open viewer")
        self.viewer.setIcon(icon("viewer"))
        self.viewer.clicked.connect(self._launch_viewer)
        artifact_layout.addWidget(self.viewer)
        layout.addWidget(self.artifact_row)
        self.viewer_notice = label("", "error", wrap=True)
        self.viewer_notice.hide()
        layout.addWidget(self.viewer_notice)

        options = QGridLayout()
        options.setVerticalSpacing(3)
        self.provider = ComboBox()
        for provider in get_args(api.Provider):
            self.provider.addItem(_PROVIDER_LABELS[provider], provider)
        self.provider.setCurrentIndex(self.provider.findData(settings.provider))
        self.provider.setAccessibleName("Provider")
        self.provider.setToolTip("Select a provider configured through the Articraft settings")
        self.model = ComboBox()
        self.model.setEditable(True)
        self.model.setInsertPolicy(ComboBox.InsertPolicy.NoInsert)
        self.model.addItems(list(_MODEL_PRESETS))
        self.model.setCurrentIndex(self.model.findText(settings.selected_model))
        self.model.setEditText(settings.selected_model)
        self.model.setAccessibleName("Model")
        self.model.setToolTip("Choose a preset or enter a custom model ID")
        model_edit = self.model.lineEdit()
        assert model_edit is not None
        model_edit.setPlaceholderText("Provider default")
        model_edit.textEdited.connect(
            lambda text: self.models.__setitem__(self.provider.currentData(), text)
        )
        self.model.activated.connect(self._select_model)
        self.provider.currentIndexChanged.connect(self._show_provider_model)
        self.effort = ComboBox()
        self.effort.setAccessibleName("Reasoning effort")
        self.effort.setToolTip("Choose the reasoning effort for this generation")
        self.effort.currentIndexChanged.connect(self._remember_effort)
        self.model.currentTextChanged.connect(self._show_effort)
        self._show_effort()
        self.format = ComboBox()
        for value in get_args(ArtifactFormat):
            self.format.addItem(
                {"auto": "Auto", "usdz": "USDZ", "fcstd": "FCStd", "urdf": "URDF"}[value], value
            )
        self.format.setCurrentIndex(self.format.findData(settings.artifact_format))
        self.format.setAccessibleName("Artifact format")
        self.format.setToolTip(
            "Auto uses FCStd for advanced mates and USDZ for conventional assemblies"
        )
        for column, (title, control) in enumerate(
            (
                ("Provider", self.provider),
                ("Model", self.model),
                ("Effort", self.effort),
                ("Artifact", self.format),
            )
        ):
            options.addWidget(label(title, "caption"), 0, column)
            options.addWidget(control, 1, column)
        options.setColumnStretch(1, 1)
        layout.addLayout(options)

        self.prompt = QPlainTextEdit()
        self.prompt.setAccessibleName("Prompt")
        self.prompt.setPlaceholderText("Describe what to build and how it should move…")
        self.prompt.setMinimumHeight(65)
        self.prompt.setTabChangesFocus(True)
        self.prompt.textChanged.connect(self._refresh)
        layout.addWidget(self.prompt, 1)
        actions = QHBoxLayout()
        self.attach = QPushButton("Reference image")
        self.attach.setIcon(icon("image"))
        self.attach.setToolTip("Attach an optional local image")
        self.attach.clicked.connect(self._choose_image)
        actions.addWidget(self.attach)
        self.image_name = label("", "caption")
        actions.addWidget(self.image_name)
        self.remove_image = icon_button("close", "Remove reference image")
        self.remove_image.clicked.connect(lambda: self._set_image(None))
        self.remove_image.hide()
        actions.addWidget(self.remove_image)
        actions.addStretch(1)
        self.cancel = QPushButton("Cancel")
        self.cancel.setToolTip("Cancel generation after any active compile finishes")
        self.cancel.clicked.connect(self._cancel)
        actions.addWidget(self.cancel)
        self.generate = QPushButton("Generate")
        self.generate.setObjectName("generate")
        self.generate.setToolTip("Generate a new object in a separate run (Ctrl+Enter)")
        self.generate.clicked.connect(self._generate)
        actions.addWidget(self.generate)
        layout.addLayout(actions)
        shortcut = QShortcut(QKeySequence("Ctrl+Return"), self)
        shortcut.activated.connect(self._generate)
        panes.addWidget(composer)

    def _choose_image(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self, "Select a reference image", "", "Images (*.png *.jpg *.jpeg *.webp *.gif *.bmp)"
        )
        if filename:
            self._set_image(Path(filename))

    def _set_image(self, image: Path | None) -> None:
        self._image = image
        self.image_name.setText(image.name if image else "")
        self.image_name.setToolTip(str(image) if image else "")
        self.remove_image.setVisible(image is not None)

    def _toggle_edit_object(self, enabled: bool) -> None:
        if enabled and self.prompt.toPlainText().strip() == self._last_prompt:
            self.prompt.clear()
        self.prompt.setPlaceholderText(
            "Describe what to change in this object…"
            if enabled
            else "Describe what to build and how it should move…"
        )
        self.generate.setText("Generate revision" if enabled else "Generate")
        self.generate.setToolTip(
            "Generate a revision of the selected object (Ctrl+Enter)"
            if enabled
            else "Generate a new object in a separate run (Ctrl+Enter)"
        )
        if enabled:
            self.prompt.setFocus()

    def _select_model(self, index: int) -> None:
        model = self.model.itemText(index)
        provider = _MODEL_PRESETS[model]
        self.models[provider] = model
        self.provider.setCurrentIndex(self.provider.findData(provider))

    def _show_provider_model(self) -> None:
        model = self.models[self.provider.currentData()]
        with QSignalBlocker(self.model):
            self.model.setCurrentIndex(self.model.findText(model))
            self.model.setEditText(model)
        self._show_effort()

    def _show_effort(self) -> None:
        provider = self.provider.currentData()
        levels = _PROVIDER_EFFORTS.get(provider, ())
        effort = self.efforts[provider]
        if provider == "anthropic" and not effort and self.model.currentText() == "claude-opus-5-5":
            effort = "medium"
        with QSignalBlocker(self.effort):
            self.effort.clear()
            self.effort.setPlaceholderText(
                "" if effort in levels else effort.capitalize() or "Default"
            )
            for level in levels:
                self.effort.addItem(level.capitalize(), level)
            self.effort.setCurrentIndex(self.effort.findData(effort))
        self.effort.setEnabled(bool(levels) and self._worker is None)

    def _remember_effort(self) -> None:
        if effort := self.effort.currentData():
            self.efforts[self.provider.currentData()] = effort

    def _generate(self) -> None:
        prompt = self.prompt.toPlainText().strip()
        if self._worker is not None or not prompt:
            return
        source_run = self._selection()[0] if self.edit_object.isChecked() else None
        request = GenerationRequest(
            prompt,
            cast(api.Provider, self.provider.currentData()),
            self.model.currentText().strip() or None,
            cast(ArtifactFormat, self.format.currentData()),
            self.output_dir,
            self._image,
            source_run=source_run,
            effort=self.effort.currentData(),
        )
        self._last_prompt = prompt
        self.show_current()
        self.live.clear()
        message = prompt + (f"\n\nReference image · {self._image.name}" if self._image else "")
        self.live.message(message, "You")
        self._live_path = None
        self._live_record = Record(status="running")
        self._duration = None
        self._active_compile = None
        self._started = time.monotonic()
        self._status = "Starting revision…" if source_run is not None else "Starting generation…"
        self.viewer_notice.hide()
        worker = self._worker = GenerationWorker(request)
        worker.progress.connect(self._event)
        worker.completed.connect(self._completed)
        worker.failed.connect(self._failed)
        worker.cancelled.connect(self._cancelled)
        worker.finished.connect(self._finished)
        self._refresh()
        self.timer.start()
        worker.start()

    def _cancel(self) -> None:
        if self._worker is not None:
            self._worker.request_cancel()
            self._status = (
                "Cancelling… Waiting for the active compile."
                if self._active_compile
                else "Cancelling…"
            )
            self._refresh()

    def _event(self, event: events.Event) -> None:
        self.live.consume(event)
        if self.cancel.isEnabled():
            match event:
                case events.TurnStarted(turn=turn):
                    self._status = f"Turn {turn}  ·  Waiting for the model"
                case events.ToolStarted(name=name):
                    self._status = (
                        "Compiling assembly…" if name == "compile" else f"Running {name}…"
                    )
                case events.ToolFinished():
                    self._status = "Reading tool feedback…"
        match event:
            case events.RunStarted(run_id=run_id):
                self._live_path = self.output_dir / run_id
            case events.ToolStarted(name="compile", call_id=call_id):
                self._active_compile = call_id
            case events.ToolFinished(name="compile", call_id=call_id) if (
                call_id == self._active_compile
            ):
                self._active_compile = None
            case events.RunFinished(cost=cost, token_usage=usage, duration=duration):
                self._duration = duration
                self._live_record.cost = cost
                self._live_record.token_usage = usage
        self._poll()

    def _poll(self) -> None:
        if self._live_path is not None and self._worker is not None:
            record, phase = run_updates(self._live_path, compiling=self._active_compile is not None)
            if record is not None:
                self._live_record = record
            if self._active_compile and (card := self.live.tools.get(self._active_compile)):
                card.phase.setText(phase)
        self._refresh()

    def _completed(self, result: api.GenerationResult) -> None:
        self._live_path = result.run_dir
        self._live_record = Record(
            run_id=result.run_id,
            status=result.status,
            result=str(result.artifact or ""),
            error=result.error,
            cost=result.cost,
            token_usage=result.token_usage,
        )
        self._status = "Generation complete" if result.succeeded else "Generation failed"
        if result.error:
            self.live.append(label(result.error, "error", wrap=True))

    def _failed(self, error: str) -> None:
        self._live_record.error = error
        self._live_record.status = "error"
        self._status = "Generation failed"
        self.live.append(label(error, "error", wrap=True))

    def _cancelled(self) -> None:
        self._live_record.error = "generation cancelled"
        self._live_record.status = "error"
        self._live_record.result = ""
        self._status = "Generation cancelled"

    def _finished(self) -> None:
        self.timer.stop()
        assert self._worker is not None
        self._worker.deleteLater()
        self._worker = None
        if self._duration is None and self._started is not None:
            self._duration = time.monotonic() - self._started
        if self._live_path is not None and (self._live_path / "record.json").is_file():
            record, _ = run_updates(self._live_path, compiling=False)
            if record is not None:
                self._live_record = record
        for card in self.live.tools.values():
            card.stop("Cancelled" if self._status == "Generation cancelled" else "Stopped")
        self._active_compile = None
        self.refresh_history()
        self._refresh()
        if self._close_when_done:
            self.close()

    def refresh_history(self) -> None:
        previous = self._history_path
        with QSignalBlocker(self.history):
            self.history.clear()
            for path, record in run_history(self.output_dir):
                item = QListWidgetItem(_run_label(path, record))
                item.setData(Qt.ItemDataRole.UserRole, str(path))
                item.setToolTip(path.name)
                self.history.addItem(item)
                if path == previous:
                    self.history.setCurrentItem(item)
                    self._history_record = record
        self.history_empty.setVisible(self.history.count() == 0)

    def show_current(self) -> None:
        self._history_path = None
        self.edit_object.setChecked(False)
        with QSignalBlocker(self.history):
            self.history.setCurrentRow(-1)
        self.chat.setCurrentWidget(self.live)
        self.viewer_notice.hide()
        self._refresh()
        if self.prompt.isEnabled():
            self.prompt.setFocus()

    def _open_history(self, item: QListWidgetItem | None) -> None:
        if item is None:
            return
        self._history_path = Path(item.data(Qt.ItemDataRole.UserRole))
        self.edit_object.setChecked(False)
        self.viewer_notice.hide()
        self.replay.clear()
        try:
            self._history_record = Record.load(self._history_path / "record.json")
            for event in history_events(self._history_path):
                self.replay.consume(event)
            if error := self._history_record.error:
                self.replay.append(label(error, "error", wrap=True))
        except (OSError, ValueError) as exc:
            self._history_record = Record(status="error")
            self.replay.append(label(f"Could not read this run. {exc}", "error", wrap=True))
        self.chat.setCurrentWidget(self.replay)
        self.replay.verticalScrollBar().setValue(0)
        self._refresh()

    def _selection(self) -> tuple[Path | None, Record]:
        if self._history_path is not None:
            return self._history_path, self._history_record
        return self._live_path, self._live_record

    def _refresh(self) -> None:
        run, record = self._selection()
        busy = self._worker is not None
        history = self._history_path is not None
        if history:
            status = _run_label(run, record).split("\n")[-1] if run is not None else "Run history"
        else:
            status = self._status
        self.status.setText(status)
        self.tokens.setText(f"{record.token_usage.get('total_tokens', 0):,}")
        self.tokens.setToolTip(
            "\n".join(f"{key}: {value:,}" for key, value in record.token_usage.items())
        )
        self.cost.setText(f"${record.cost:.8f}".rstrip("0").rstrip("."))
        duration = self._duration if not history or run == self._live_path else None
        if duration is None and not history and self._started is not None:
            duration = time.monotonic() - self._started
        self.elapsed.setText(f"{duration:.1f}s" if duration is not None else "—")
        self.elapsed.setToolTip("Elapsed wall time for this generation session")

        artifact = recorded_artifact(run, record.result) if run is not None else None
        can_edit = (
            not busy
            and record.status == "success"
            and artifact is not None
            and run is not None
            and (run / "workspace" / "main.py").is_file()
        )
        if not can_edit:
            self.edit_object.setChecked(False)
        self.edit_object.setEnabled(can_edit)
        self.edit_object.setToolTip(
            "Use this object's source to generate a revision"
            if can_edit
            else "Select a completed object with saved source to edit"
        )
        self.artifact_row.setVisible(run is not None)
        self.artifact_name.setText(artifact.name if artifact else "Run files")
        self.artifact_name.setToolTip(str(artifact or run) if run is not None else "")
        viewer_text = {
            ".fcstd": "Open Chrono viewer",
            ".usdz": "Open USDZ viewer",
            ".urdf": "Open URDF viewer",
        }.get(artifact.suffix.lower() if artifact else "")
        self.viewer.setVisible(viewer_text is not None)
        if viewer_text is not None:
            self.viewer.setText(viewer_text)
        self.current.setText(
            "Current generation" if busy or self._started is not None else "New generation"
        )
        self.generate.setEnabled(not busy and bool(self.prompt.toPlainText().strip()))
        self.cancel.setEnabled(busy and not self._status.startswith("Cancelling"))
        for widget in (
            self.prompt,
            self.attach,
            self.remove_image,
            self.provider,
            self.model,
            self.format,
        ):
            widget.setEnabled(not busy)
        self.effort.setEnabled(not busy and self.effort.count() > 0)

    def _open_folder(self) -> None:
        run, _ = self._selection()
        if run is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(run)))

    def _launch_viewer(self) -> None:
        run, record = self._selection()
        artifact = recorded_artifact(run, record.result) if run is not None else None
        if artifact is None or run is None:
            return
        self.viewer_notice.hide()
        if artifact in self._viewers:
            return
        try:
            program, arguments = viewer_command(run, artifact)
        except ValueError as exc:
            self._viewer_error(str(exc))
            return
        process = self._viewers[artifact] = QProcess(self)
        process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        output = ""

        def read_output() -> None:
            nonlocal output
            chunk = bytes(process.readAllStandardOutput().data()).decode(errors="replace")
            output = (output + chunk)[-4000:]

        def finished(code: int) -> None:
            read_output()
            if code:
                self._viewer_error(output.strip() or f"Viewer exited with status {code}.")
            self._viewers.pop(artifact, None)
            process.deleteLater()

        def error() -> None:
            if process.error() == QProcess.ProcessError.FailedToStart:
                self._viewer_error(process.errorString())
                self._viewers.pop(artifact, None)
                process.deleteLater()

        process.readyReadStandardOutput.connect(read_output)
        process.finished.connect(finished)
        process.errorOccurred.connect(error)
        process.start(program, arguments)

    def _viewer_error(self, text: str) -> None:
        self.viewer_notice.setText(text)
        self.viewer_notice.show()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._worker is not None:
            self._close_when_done = True
            self._cancel()
            event.ignore()
            return
        for process in list(self._viewers.values()):
            with suppress(RuntimeError):
                process.kill()
                process.waitForFinished(100)
        event.accept()


def run_gui(settings: Settings, *, output_dir: Path | None = None) -> int:
    app = QApplication(sys.argv[:1])
    app.setApplicationName(_APP_TITLE)
    app.setStyle("Fusion")
    app.setFont(QFont("Inter"))
    app.setStyleSheet(STYLE)
    window = MainWindow(settings, output_dir=output_dir)
    window.show()
    return app.exec()
