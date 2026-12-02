"""Articraft's desktop generation workbench."""

from __future__ import annotations

import sys
import time
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from typing import cast, get_args

from PySide6.QtCore import QProcess, QSignalBlocker, Qt, QTimer, QUrl
from PySide6.QtGui import QCloseEvent, QColor, QDesktopServices, QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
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
from articraft.gui_components import (
    STYLE,
    ComboBox,
    Transcript,
    VerdictPanel,
    icon,
    icon_button,
    label,
)
from articraft.gui_runtime import (
    GenerationRequest,
    GenerationWorker,
    history_events,
    last_attempt,
    recorded_artifact,
    run_history,
    run_updates,
    viewer_command,
)
from articraft.settings import Settings
from articraft.verdict import RunVerdict, money, original_run, read_verdict, run_mode

_PROVIDER_LABELS = {
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "gemini": "Gemini",
    "openrouter": "OpenRouter",
    "deepseek": "DeepSeek",
}


def _run_label(run_dir: Path, record: Record) -> str:
    date, clock, slug = [*run_dir.name.split("-", 2), "", ""][:3]
    try:
        stamp = datetime.strptime(date + clock, "%Y%m%d%H%M%S").strftime("%b %d · %H:%M")
    except ValueError:
        slug, stamp = run_dir.name, ""
    name = slug.replace("-", " ").capitalize() or run_dir.name
    if record.error == "generation cancelled":
        status = "Cancelled"
    elif record.status == "success" and run_mode(run_dir) == "baseline":
        # Not verified, or the verdict of its full re-check: same label as the badge.
        status = read_verdict(run_dir).label
    elif record.status in {"success", "error"}:
        # PASS, the needs-review pass, or FAIL; the reasons show when the run is selected.
        status = record.verdict.split(":", 1)[0]
    else:
        status = record.status.capitalize()
    return f"{name}\n{stamp + '  ·  ' if stamp else ''}{status}"


def _group_item(group: str) -> QListWidgetItem:
    """A non-selectable header for a folder of runs, e.g. "eval / full"."""
    item = QListWidgetItem(group.replace("/", " / "))
    item.setFlags(Qt.ItemFlag.NoItemFlags)
    item.setForeground(QColor("#9fb2c9"))
    font = item.font()
    font.setBold(True)
    item.setFont(font)
    return item


class MainWindow(QMainWindow):
    def __init__(self, settings: Settings, *, output_dir: Path | None = None) -> None:
        super().__init__()
        self.output_dir = (output_dir or settings.output_dir).expanduser().resolve()
        self.models = {
            provider: api._resolved_settings(settings, provider=provider).selected_model
            for provider in get_args(api.Provider)
        }
        self.setWindowTitle("Articraft")
        self.setMinimumSize(760, 590)
        self.resize(1180, 810)
        self._worker: GenerationWorker | None = None
        self._close_when_done = False
        self._image: Path | None = None
        self._live_path: Path | None = None
        self._live_record = Record()
        self._history_path: Path | None = None
        self._history_record = Record()
        self._history_facts = Record()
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
        heading.addWidget(label("Articraft", "title"))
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
        self.elapsed = self._metric(top, "Elapsed")
        main.addWidget(header)
        self.verdict_panel = VerdictPanel()
        main.addWidget(self.verdict_panel)
        self._verdict_cache: tuple[tuple[object, ...], RunVerdict] | None = None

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

        options = QHBoxLayout()
        self.provider = ComboBox()
        for provider in get_args(api.Provider):
            self.provider.addItem(_PROVIDER_LABELS[provider], provider)
        self.provider.setCurrentIndex(self.provider.findData(settings.provider))
        self.provider.setAccessibleName("Provider")
        self.provider.setToolTip("Select a provider configured through the Articraft settings")
        options.addWidget(label("Provider", "caption"))
        options.addWidget(self.provider)
        self.model = QLineEdit(settings.selected_model)
        self.model.setAccessibleName("Model")
        self.model.setPlaceholderText("Provider default")
        self.model.setToolTip("Enter a model ID supported by the selected provider")
        self.model.textEdited.connect(
            lambda text: self.models.__setitem__(self.provider.currentData(), text)
        )
        self.provider.currentIndexChanged.connect(
            lambda: self.model.setText(self.models[self.provider.currentData()])
        )
        options.addWidget(label("Model", "caption"))
        options.addWidget(self.model, 1)
        self.format = ComboBox()
        for value in get_args(ArtifactFormat):
            self.format.addItem({"auto": "Auto", "usdz": "USDZ", "fcstd": "FCStd"}[value], value)
        self.format.setCurrentIndex(self.format.findData(settings.artifact_format))
        self.format.setAccessibleName("Artifact format")
        self.format.setToolTip(
            "Auto uses FCStd for advanced mates and USDZ for conventional assemblies"
        )
        options.addWidget(label("Artifact", "caption"))
        options.addWidget(self.format)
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

    def _generate(self) -> None:
        prompt = self.prompt.toPlainText().strip()
        if self._worker is not None or not prompt:
            return
        source_run = self._selection()[0] if self.edit_object.isChecked() else None
        request = GenerationRequest(
            prompt,
            cast(api.Provider, self.provider.currentData()),
            self.model.text().strip() or None,
            cast(ArtifactFormat, self.format.currentData()),
            self.output_dir,
            self._image,
            source_run=source_run,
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
            duration=result.duration,
            repair_rounds=result.repair_rounds,
            needs_review=result.needs_review,
            review_reasons=list(result.review_reasons),
        )
        # PASS, the needs-review pass, or FAIL, with the reasons below.
        self._status = result.verdict.split(":", 1)[0]
        if result.needs_review:
            reasons = "\n".join(f"• {reason}" for reason in result.review_reasons)
            self.live.append(label(f"Check before you trust this build:\n{reasons}", wrap=True))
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
            group_shown = None
            for group, path, record in run_history(self.output_dir):
                if group != group_shown:
                    group_shown = group
                    if group:
                        self.history.addItem(_group_item(group))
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
        if item is None or not item.data(Qt.ItemDataRole.UserRole):
            return
        self._history_path = Path(item.data(Qt.ItemDataRole.UserRole))
        self.edit_object.setChecked(False)
        self.viewer_notice.hide()
        self.replay.clear()
        try:
            self._history_record = Record.load(self._history_path / "record.json")
            # A re-check copy replays and reports its original agent run.
            original = original_run(self._history_path)
            self._history_facts = (
                Record.load(original / "record.json") if original else self._history_record
            )
            for event in history_events(original or self._history_path):
                self.replay.consume(event)
            if error := self._history_record.error:
                self.replay.append(label(error, "error", wrap=True))
        except (OSError, ValueError) as exc:
            self._history_record = self._history_facts = Record(status="error")
            self.replay.append(label(f"Could not read this run. {exc}", "error", wrap=True))
        self.chat.setCurrentWidget(self.replay)
        self.replay.verticalScrollBar().setValue(0)
        self._refresh()

    def _verdict(self, run: Path | None, record: Record) -> RunVerdict | None:
        """The finished run's verdict, read once per record change (refresh polls often)."""
        if run is None or record.status not in {"success", "error"}:
            return None
        key = (run, record.status, record.error, record.cost, record.attempts)
        if self._verdict_cache is None or self._verdict_cache[0] != key:
            self._verdict_cache = (key, read_verdict(run))
        return self._verdict_cache[1]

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
        self.verdict_panel.show_verdict(self._verdict(run, record))
        # Cost, tokens and time come from the original run for a re-check copy.
        facts = self._history_facts if history else record
        self.tokens.setText(f"{facts.token_usage.get('total_tokens', 0):,}")
        self.tokens.setToolTip(
            "\n".join(f"{key}: {value:,}" for key, value in facts.token_usage.items())
        )
        self.cost.setText(money(facts.cost))
        duration = self._duration if not history or run == self._live_path else None
        if duration is None and not history and self._started is not None:
            duration = time.monotonic() - self._started
        if duration is None and facts.duration > 0:
            duration = facts.duration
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
        viewable, failed = self._viewable(run, record)
        self.viewer.setVisible(viewable is not None)
        if viewable is not None:
            text = (
                "Open Chrono viewer" if viewable.suffix.lower() == ".fcstd" else "Open USDZ viewer"
            )
            self.viewer.setText(f"{text} (last attempt, failed checks)" if failed else text)
            self.viewer.setToolTip(
                f"{viewable.name} is the last attempt; it did not pass the checks" if failed else ""
            )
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

    def _open_folder(self) -> None:
        run, _ = self._selection()
        if run is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(run)))

    @staticmethod
    def _viewable(run: Path | None, record: Record) -> tuple[Path | None, bool]:
        """The artifact the viewer button opens, and whether it is a failed last attempt."""
        if run is None:
            return None, False
        artifact = recorded_artifact(run, record.result)
        if artifact is not None:
            viewable = artifact.suffix.lower() in (".fcstd", ".usdz")
            return (artifact if viewable else None), False
        if record.status == "error" and (attempt := last_attempt(run)) is not None:
            return attempt, True
        return None, False

    def _launch_viewer(self) -> None:
        run, record = self._selection()
        artifact, _ = self._viewable(run, record)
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
    app.setApplicationName("Articraft")
    app.setStyle("Fusion")
    app.setFont(QFont("Inter"))
    app.setStyleSheet(STYLE)
    window = MainWindow(settings, output_dir=output_dir)
    window.show()
    return app.exec()
