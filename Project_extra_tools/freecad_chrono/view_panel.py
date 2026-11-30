"""Reusable Qt controls for a live position-assembly session."""

from __future__ import annotations

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from view_session import Target, Trace, ViewerSession


class ControlPanel(QWidget):
    def __init__(self, session: ViewerSession, label: str, size: float) -> None:
        super().__init__()
        self.session = session
        self.size = size
        self.highlighted_body: str | None = None
        self.setWindowTitle(f"Articraft Controls - {label}")
        self.resize(580, 750)
        layout = QVBoxLayout(self)
        playback = QHBoxLayout()
        self.play_button = QPushButton("Play")
        self.play_button.clicked.connect(self.toggle_play)
        self.step_button = QPushButton("Step")
        self.step_button.clicked.connect(self._step)
        reset = QPushButton("Reset")
        reset.clicked.connect(self._reset)
        speed = QDoubleSpinBox()
        speed.setRange(0.01, max(100.0, session.speed))
        speed.setDecimals(2)
        speed.setSingleStep(0.1)
        speed.setValue(session.speed)
        speed.setSuffix("x")
        speed.setAccessibleName("Driver speed")
        speed.valueChanged.connect(self._set_speed)
        for widget in (self.play_button, self.step_button, reset, QLabel("Drive speed"), speed):
            playback.addWidget(widget)
        layout.addLayout(playback)
        playback_mode = QHBoxLayout()
        self.time = QLabel()
        playback_mode.addWidget(self.time, 1)
        loop = QCheckBox("Loop")
        loop.setEnabled(len(session.steps) > 1)
        loop.setToolTip("Repeat the stored motion in the same direction.")
        loop.toggled.connect(self._set_loop)
        playback_mode.addWidget(loop)
        layout.addLayout(playback_mode)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Joint", "DOF", "Position", "Limits"])
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.keys: list[str | None] = []
        for name, joint in session.engine.data["joints"].items():
            for axis in joint["axes"] or (None,):
                row = self.table.rowCount()
                self.table.insertRow(row)
                key = f"{name}.{axis}" if axis else None
                self.keys.append(key)
                limits = joint["limits"].get(axis)
                bounds = f"{limits[0]:.6g} … {limits[1]:.6g}" if limits else "—"
                if axis:
                    bounds += f" {self._unit(key)}"
                for col, value in enumerate((name, axis or "Fixed", "—", bounds)):
                    cell = QTableWidgetItem(value)
                    cell.setToolTip(value)
                    self.table.setItem(row, col, cell)
        layout.addWidget(self.table, stretch=1)
        edit = QHBoxLayout()
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setAccessibleName("Joint position slider")
        self.slider.setRange(0, 2000)
        self.slider.valueChanged.connect(self._slide)
        self.position = QLineEdit()
        self.position.setAccessibleName("Joint position")
        self.position.returnPressed.connect(self._submit)
        self.apply = QPushButton("Set position")
        self.apply.clicked.connect(self._submit)
        self.unit = QLabel()
        for widget in (self.slider, self.position, self.unit, self.apply):
            edit.addWidget(widget)
        layout.addLayout(edit)
        self.table.currentCellChanged.connect(self._select_joint)
        self.span = (-1.0, 1.0)

        trajectory = QGroupBox("Trajectories")
        form = QFormLayout(trajectory)
        self.body = QComboBox()
        self.body.addItem("No body")
        for name in session.engine.bodies:
            if name is not None:
                self.body.addItem(name, name)
        self.body.setToolTip(
            "Choose a body to highlight it. Choose No body to clear the highlight."
        )
        self.body.activated.connect(self._highlight_body)
        form.addRow("Track body", self.body)
        xyz = QHBoxLayout()
        self.local = [QLineEdit("0") for _ in range(3)]
        for name, field in zip("XYZ", self.local, strict=True):
            field.setAccessibleName(f"Local {name} (m)")
            xyz.addWidget(QLabel(name))
            xyz.addWidget(field)
        self.track = QPushButton("Add trace")
        self.track.clicked.connect(self._track)
        self.body.currentIndexChanged.connect(self._body_changed)
        self._body_changed()
        xyz.addWidget(self.track)
        form.addRow("Local point (m)", xyz)
        self.compare = QComboBox()
        self.compare.addItem("Match target by tracking point")
        self.compare.addItems([target.name for target in session.targets])
        if session.targets:
            form.addRow("Compare with", self.compare)
        choose = QHBoxLayout()
        self.curves = QComboBox()
        self.curves.setAccessibleName("Trajectory")
        self.curves.currentIndexChanged.connect(self._select_curve)
        self.visible = QCheckBox("Show")
        self.visible.toggled.connect(self._set_visible)
        self.clear = QPushButton("Clear selected")
        self.clear.clicked.connect(self._clear)
        for widget in (self.curves, self.visible, self.clear):
            choose.addWidget(widget)
        form.addRow("Selected curve", choose)
        self.error = QLabel()
        form.addRow("Deviation", self.error)
        layout.addWidget(trajectory)
        self.items: list[Target | Trace] = []
        for item in (*session.targets, *session.traces):
            self._add_curve(item)
        self._select_curve()

        self.diagnostics = QPlainTextEdit()
        self.diagnostics.setAccessibleName("Solver diagnostics and residuals")
        self.diagnostics.setReadOnly(True)
        self.diagnostics.setMinimumHeight(125)
        layout.addWidget(self.diagnostics)
        row = next((i for i, key in enumerate(self.keys) if key and session.editable(key)), -1)
        if row >= 0:
            self.table.setCurrentCell(row, 0)
        self._select_joint()
        self.refresh()

    @staticmethod
    def _unit(key: str | None) -> str:
        return "rad" if key and key.rsplit(".", 1)[1].startswith("rot") else "m"

    def _key(self) -> str | None:
        row = self.table.currentRow()
        return self.keys[row] if row >= 0 else None

    def _select_joint(self) -> None:
        key = self._key()
        enabled = key is not None and self.session.editable(key)
        for widget in (self.slider, self.position, self.apply):
            widget.setEnabled(enabled)
        self.unit.setText(self._unit(key) if key else "")
        if key:
            name, axis = key.rsplit(".", 1)
            limits = self.session.engine.data["joints"][name]["limits"].get(axis)
            self.slider.setToolTip(
                "" if limits else "Unbounded joint. Enter any value in the field."
            )
        self._show_position(force=True)

    def _show_position(self, *, force: bool = False) -> None:
        key = self._key()
        if key is None:
            self.position.clear()
            return
        value = self.session.valid["positions"][key]
        if force or not self.position.hasFocus():
            self.position.setText(f"{value:.9g}")
        name, axis = key.rsplit(".", 1)
        limits = self.session.engine.data["joints"][name]["limits"].get(axis)
        radius = 6.283185307 if axis.startswith("rot") else max(0.001, self.size)
        if limits or force or not self.span[0] <= value <= self.span[1]:
            self.span = limits if limits else (value - radius, value + radius)
        low, high = self.span
        with QSignalBlocker(self.slider):
            self.slider.setValue(round(2000 * (value - low) / (high - low)) if high > low else 0)

    def _submit(self) -> None:
        try:
            value = float(self.position.text())
        except ValueError:
            value = float("nan")
        self._command(value)

    def _slide(self, value: int) -> None:
        low, high = self.span
        self._command(low + (high - low) * value / 2000)

    def _command(self, value: float) -> None:
        key = self._key()
        if key is not None:
            self.session.set_position(key, value)
            self._show_position(force=not self.slider.isSliderDown())
            self.refresh()

    def toggle_play(self) -> None:
        if self.session.playing:
            self.session.playing = False
        else:
            self.session.play()
        self.refresh()

    def _step(self) -> None:
        self.session.step()
        self.refresh()

    def _reset(self) -> None:
        self.session.reset()
        self.refresh()

    def _set_speed(self, speed: float) -> None:
        self.session.speed = speed

    def _set_loop(self, enabled: bool) -> None:
        self.session.set_loop(enabled)
        self.refresh()

    def _add_curve(self, curve: Trace | Target) -> None:
        self.items.append(curve)
        prefix = "Target · " if isinstance(curve, Target) else "Trace · "
        self.curves.addItem(prefix + curve.name)

    def _body_changed(self) -> None:
        self.highlighted_body = None
        self.track.setEnabled(self.body.currentData() is not None)

    def _highlight_body(self, index: int) -> None:
        self.highlighted_body = self.body.itemData(index)

    def _track(self) -> None:
        body = self.body.currentData()
        if body is None:
            return
        try:
            x, y, z = (float(field.text()) for field in self.local)
            index = self.compare.currentIndex()
            target = self.session.targets[index - 1] if index > 0 else None
            trace = self.session.add_trace(body, (x, y, z), target=target)
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        self._add_curve(trace)
        self.curves.setCurrentIndex(len(self.items) - 1)

    def _curve(self) -> Target | Trace | None:
        index = self.curves.currentIndex()
        return self.items[index] if index >= 0 else None

    def _select_curve(self) -> None:
        curve = self._curve()
        self.clear.setEnabled(curve is not None)
        self.visible.setEnabled(curve is not None)
        with QSignalBlocker(self.visible):
            self.visible.setChecked(curve is not None and curve.visible)
        if curve is not None:
            self.body.setCurrentIndex(self.body.findData(curve.body))
            for field, value in zip(self.local, curve.point, strict=True):
                field.setText(f"{value:.9g}")
        self._show_deviation()

    def _show_deviation(self) -> None:
        curve = self._curve()
        if isinstance(curve, Target):
            curve = next((t for t in self.session.traces if t.target is curve), None)
        if curve is None or curve.latest is None:
            self.error.setText("—")
        else:
            self.error.setText(f"{curve.latest:.6g} m · peak {curve.peak:.6g} m")

    def _set_visible(self, visible: bool) -> None:
        if (curve := self._curve()) is not None:
            curve.visible = visible

    def _clear(self) -> None:
        if (curve := self._curve()) is not None:
            self.session.clear(curve)
        self._show_deviation()

    def refresh(self) -> None:
        session = self.session
        self.play_button.setEnabled(len(session.steps) > 1)
        self.play_button.setText("Pause" if session.playing else "Play")
        self.step_button.setEnabled(session.next_index is not None)
        time = f"{session.valid['time']:.4f} s"
        if len(session.steps) == 1:
            time += " · No stored drives. Use the joint controls."
        self.time.setText(time)
        for row, key in enumerate(self.keys):
            if key:
                self.table.item(row, 2).setText(
                    f"{session.valid['positions'][key]:.7g} {self._unit(key)}"
                )
        self._show_position()
        self._show_deviation()
        summary = session.diagnostic or "Position solve accepted"
        residuals = "\n".join(f"{key}  {value:.6g}" for key, value in session.residuals.items())
        text = f"{summary}\n\nResiduals\n{residuals or '—'}"
        if self.diagnostics.toPlainText() != text:
            self.diagnostics.setPlainText(text)
