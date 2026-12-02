"""Articraft desktop styling and transcript widgets."""

from __future__ import annotations

import html
import json
from collections.abc import Mapping
from itertools import pairwise
from pathlib import Path
from typing import Any

from PySide6.QtCore import QPointF, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QIcon, QPainter, QPaintEvent, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from articraft.agent import events
from articraft.agent.harness import _tool_label
from articraft.verdict import RunVerdict

STYLE = """
QMainWindow, QWidget#workbench, QScrollArea, QWidget#conversation { background: #252e3b; }
QWidget { color: #f5f8fc; font-size: 13px; }
QWidget#history { background: #1c2430; }
QWidget#composer, QWidget#runHeader { background: #344050; }
QLabel[role="title"] { font-size: 21px; font-weight: 650; }
QLabel[role="heading"] { font-size: 15px; font-weight: 650; }
QLabel[role="muted"], QLabel[role="caption"] { color: #d1ddeb; }
QLabel[role="caption"] { font-size: 12px; }
QLabel[role="value"] { font-size: 15px; font-weight: 650; }
QLabel[role="agent"] { color: #c1d7f9; font-weight: 650; }
QLabel[role="status"] { color: #c5dcff; }
QLabel[role="error"] { color: #f3a9a5; }
QWidget#bubble { background: #394658; border-radius: 10px; }
QWidget#userBubble { background: #375473; border-radius: 10px; }
QWidget#toolCard, QWidget#artifact { background: #3d4a5e; border-radius: 8px; }
QLineEdit, QPlainTextEdit, QComboBox {
    background: #222b37; border: 1px solid #6d7e94; border-radius: 7px;
    placeholder-text-color: #c2cfe0;
    padding: 6px 9px; selection-background-color: #345f9d;
}
QComboBox { padding-right: 21px; }
QComboBox::drop-down { width: 20px; border: 0; }
QComboBox QAbstractItemView {
    background: #394658; color: #f5f8fc; border: 1px solid #6d7e94;
    selection-background-color: #406084; padding: 4px;
}
QPlainTextEdit:focus, QLineEdit:focus, QComboBox:focus { border-color: #78a9ff; }
QPlainTextEdit#log {
    background: #263140; color: #e6eef8; border: 0; border-radius: 6px;
    font-family: "DejaVu Sans Mono", monospace; font-size: 12px;
}
QPushButton, QToolButton {
    background: #475970; border: 1px solid transparent; border-radius: 7px;
    padding: 6px 11px; min-height: 19px; font-weight: 550;
}
QPushButton:hover, QToolButton:hover { background: #536b89; }
QPushButton:focus, QToolButton:focus { border-color: #78a9ff; }
QPushButton#editObject:checked { background: #324459; border-color: #78a9ff; }
QPushButton#generate { background: #78a9ff; color: #102038; font-weight: 700; }
QPushButton#generate:hover { background: #8cb6f6; }
QPushButton#generate:focus { border-color: #102038; }
QPushButton:disabled, QToolButton:disabled, QPushButton#generate:disabled {
    background: #3d4a5e; color: #b7c4d7;
}
QToolButton#iconButton { background: transparent; padding: 4px; min-width: 24px; }
QToolButton#iconButton:hover { background: #475970; }
QToolButton#disclosure {
    background: transparent; padding: 5px 6px; color: #d4e0f0; text-align: left;
}
QToolButton#disclosure:hover { background: #43536b; }
QListWidget { background: transparent; border: 0; padding: 0; outline: 0; }
QListWidget::item {
    padding: 10px 9px; border-radius: 7px; margin-bottom: 3px;
    border-bottom: 1px solid #414f62;
}
QListWidget::item:hover { background: #344050; }
QListWidget::item:selected {
    background: #324459; color: #f5f8fc; border-left: 3px solid #78a9ff; padding-left: 6px;
}
QSplitter::handle { background: #56677e; }
QSplitter::handle:hover { background: #82a8df; }
QScrollArea { border: 0; }
QScrollBar { background: transparent; margin: 2px; }
QScrollBar:vertical { width: 9px; }
QScrollBar:horizontal { height: 9px; }
QScrollBar::handle { background: #73859d; min-height: 22px; min-width: 22px; border-radius: 3px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
QToolTip { color: #f5f8fc; background: #3d4a5e; border: 1px solid #6d7e94; padding: 5px; }
QWidget#verdictPanel { background: #2c3644; border-bottom: 1px solid #3d4a5e; }
QLabel#verdictBadge { font-size: 20px; font-weight: 750; padding: 7px 16px; border-radius: 8px; }
QLabel#verdictBadge[level="pass"] { background: #2f8a55; color: #ffffff; }
QLabel#verdictBadge[level="review"] { background: #e0a526; color: #241904; }
QLabel#verdictBadge[level="fail"] { background: #c8443a; color: #ffffff; }
QLabel#verdictBadge[level="unknown"] { background: #5b6878; color: #ffffff; }
QLabel[role="reason"] { color: #f5f8fc; font-size: 14px; }
QLabel[role="note"] { color: #9fb2c9; font-size: 12px; font-style: italic; }
"""

_ICONS = {
    "sidebar": (((3, 3), (15, 3), (15, 15), (3, 15), (3, 3)), ((7, 3), (7, 15))),
    "refresh": (
        ((14, 7), (12, 4), (8, 3), (4, 5), (3, 9), (5, 13), (9, 15), (13, 13)),
        ((14, 3), (14, 7), (10, 7)),
    ),
    "image": (
        ((3, 4), (15, 4), (15, 14), (3, 14), (3, 4)),
        ((3, 12), (7, 8), (10, 11), (12, 9), (15, 12)),
    ),
    "close": (((5, 5), (13, 13)), ((5, 13), (13, 5))),
    "folder": (((3, 5), (8, 5), (10, 7), (15, 7), (15, 14), (3, 14), (3, 5)),),
    "viewer": (((4, 4), (14, 4), (14, 14), (4, 14), (4, 4)), ((8, 8), (12, 8), (12, 12))),
    "right": (((7, 4), (12, 9), (7, 14)),),
    "down": (((4, 7), (9, 12), (14, 7)),),
}


def icon(name: str) -> QIcon:
    pixmap = QPixmap(36, 36)
    pixmap.setDevicePixelRatio(2)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor("#ccd9ec"), 1.4)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    for path in _ICONS[name]:
        for first, second in pairwise(path):
            painter.drawLine(QPointF(*first), QPointF(*second))
    painter.end()
    return QIcon(pixmap)


def label(text: str, role: str = "", *, wrap: bool = False) -> QLabel:
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setProperty("role", role)
    widget.setWordWrap(wrap)
    return widget


def icon_button(name: str, tooltip: str) -> QToolButton:
    widget = QToolButton()
    widget.setObjectName("iconButton")
    widget.setIcon(icon(name))
    widget.setToolTip(tooltip)
    widget.setAccessibleName(tooltip)
    return widget


class ComboBox(QComboBox):
    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        icon("down").paint(painter, self.width() - 21, (self.height() - 16) // 2, 16, 16)
        painter.end()


def _pretty(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


class ToolCard(QWidget):
    def __init__(self, event: events.ToolStarted) -> None:
        super().__init__()
        self.setObjectName("toolCard")
        self.arguments = event.arguments
        self.result: events.ToolFinished | None = None
        self.stopped = ""
        self.name = event.name
        self.title = (
            "Compiler"
            if self.name == "compile"
            else _tool_label({"name": self.name, "arguments": self.arguments})[:120]
        )
        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(7, 4, 7, 5)
        self.button = QToolButton()
        self.button.setObjectName("disclosure")
        self.button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.button.setCheckable(True)
        self.button.setIcon(icon("right"))
        self.button.setText(f"{self.title}  ·  Running")
        self.button.setToolTip("Expand tool arguments and output")
        self.button.toggled.connect(self._toggle)
        row = QHBoxLayout()
        row.addWidget(self.button, 1)
        self.phase = label("", "caption")
        row.addWidget(self.phase)
        self.layout_.addLayout(row)
        self.log: QPlainTextEdit | None = None

    def finish(self, event: events.ToolFinished) -> None:
        self.result = event
        result = event.payload.get("result")
        status = result.get("status", "completed") if isinstance(result, Mapping) else "completed"
        if event.payload.get("error"):
            status = "error"
        timing = f"  ·  {event.duration:.1f}s" if event.duration is not None else ""
        outcome = {"success": "Passed", "error": "Failed"}.get(status, str(status).capitalize())
        self.button.setText(f"{self.title}  ·  {outcome}{timing}")
        self.phase.clear()
        if self.log is not None:
            self.log.setPlainText(self._text())

    def stop(self, status: str) -> None:
        if self.result is None:
            self.stopped = status
            self.button.setText(f"{self.title}  ·  {status}")
            self.phase.clear()
            if self.log is not None:
                self.log.setPlainText(self._text())

    def _toggle(self, opened: bool) -> None:
        self.button.setIcon(icon("down" if opened else "right"))
        if opened and self.log is None:
            self.log = QPlainTextEdit()
            self.log.setObjectName("log")
            self.log.setReadOnly(True)
            self.log.setFrameShape(QFrame.Shape.NoFrame)
            self.log.setFixedHeight(190)
            self.log.setPlainText(self._text())
            self.layout_.addWidget(self.log)
        if self.log is not None:
            self.log.setVisible(opened)

    def _text(self) -> str:
        try:
            args = _pretty(json.loads(self.arguments))
        except ValueError:
            args = self.arguments
        sections = (
            [f"Arguments\n{args}"] if self.arguments != "{}" or self.name != "compile" else []
        )
        if self.result is not None:
            payload = self.result.payload
            result = payload.get("result")
            if self.name == "compile" and isinstance(result, Mapping):
                report = result.get("compile_report") or {}
                signals = result.get("compile_signals")
                if isinstance(report, Mapping):
                    signals = report.get("signals_text") or signals
                sections.extend(
                    f"{heading}\n{value}"
                    for heading, value in (
                        ("Feedback", signals),
                        ("Error", result.get("error")),
                        ("Compiler output", result.get("stdout")),
                        ("Compiler log", result.get("stderr")),
                        ("Traceback", result.get("traceback")),
                    )
                    if value
                )
                if not sections:
                    sections.append(_pretty(result))
            else:
                sections.append(_pretty(payload.get("error") or result or payload))
        if self.stopped:
            sections.append(self.stopped)
        return "\n\n".join(sections) or "Waiting for compiler feedback."


class VerdictPanel(QWidget):
    """Badge plus plain-English reasons and run facts for the selected run."""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("verdictPanel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 12, 22, 12)
        layout.setSpacing(7)
        row = QHBoxLayout()
        self.badge = QLabel()
        self.badge.setObjectName("verdictBadge")
        self.badge.setAccessibleName("Verdict")
        row.addWidget(self.badge)
        row.addStretch(1)
        layout.addLayout(row)
        self.reasons = label("", "reason", wrap=True)
        self.reasons.setAccessibleName("Verdict reasons")
        layout.addWidget(self.reasons)
        self.facts = label("", "caption", wrap=True)
        self.facts.setAccessibleName("Run facts")
        layout.addWidget(self.facts)
        # Grey note for a re-check copy, with a link to the original run's folder.
        self.note = QLabel()
        self.note.setProperty("role", "note")
        self.note.setTextFormat(Qt.TextFormat.RichText)
        self.note.setOpenExternalLinks(True)
        self.note.setAccessibleName("Re-check note")
        layout.addWidget(self.note)
        self.hide()

    def show_verdict(self, verdict: RunVerdict | None, original: Path | None = None) -> None:
        if verdict is None:
            self.hide()
            return
        self.badge.setText(verdict.label)
        self.badge.setProperty("level", verdict.level)
        self.badge.style().unpolish(self.badge)
        self.badge.style().polish(self.badge)
        self.reasons.setText("\n".join(f"• {reason}" for reason in verdict.reasons))
        self.reasons.setVisible(bool(verdict.reasons))
        self.facts.setText(verdict.facts.replace(" · ", "   ·   "))
        if verdict.note:
            name = html.escape(verdict.original_run)
            link = (
                f'<a style="color:#9fb2c9" href="{QUrl.fromLocalFile(str(original)).toString()}">'
                f"{name}</a>"
                if original is not None
                else name
            )
            self.note.setText(f"{html.escape(verdict.note)} · original run: {link}")
        self.note.setVisible(bool(verdict.note))
        self.show()


class Transcript(QScrollArea):
    def __init__(self) -> None:
        super().__init__()
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        canvas = QWidget()
        canvas.setObjectName("conversation")
        self.body = QVBoxLayout(canvas)
        self.body.setContentsMargins(26, 20, 26, 20)
        self.body.setSpacing(9)
        self.body.addStretch(1)
        self.setWidget(canvas)
        self.tools: dict[str, ToolCard] = {}
        self.follow = True

    def clear(self) -> None:
        self.tools.clear()
        while self.body.count() > 1:
            item = self.body.takeAt(0)
            if item is not None and (widget := item.widget()) is not None:
                widget.hide()
                widget.deleteLater()

    def append(self, widget: QWidget) -> None:
        bar = self.verticalScrollBar()
        follow = self.follow and bar.maximum() - bar.value() < 36
        self.body.insertWidget(self.body.count() - 1, widget)
        if follow:
            QTimer.singleShot(0, self._bottom)

    def _bottom(self) -> None:
        bar = self.verticalScrollBar()
        bar.setValue(bar.maximum())

    def message(self, text: str, who: str = "Articraft") -> None:
        bubble = QWidget()
        is_user = who == "You"
        bubble.setObjectName("userBubble" if is_user else "bubble")
        content = QVBoxLayout(bubble)
        content.setContentsMargins(14, 10, 14, 12)
        content.setSpacing(5)
        content.addWidget(label(who, "agent" if not is_user else "heading"))
        text_widget = label(text, wrap=True)
        text_widget.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        content.addWidget(text_widget)
        row_widget = QWidget()
        row = QHBoxLayout(row_widget)
        row.setContentsMargins(0, 0, 0, 0)
        row.addSpacing(72 if is_user else 0)
        row.addWidget(bubble, 1)
        row.addSpacing(0 if is_user else 52)
        self.append(row_widget)

    def consume(self, event: events.Event | str) -> None:
        match event:
            case str():
                self.message(event, "You")
            case events.AssistantMessage(text=text) if text.strip():
                self.message(text)
            case events.ToolStarted(call_id=call_id):
                card = self.tools[call_id] = ToolCard(event)
                self.append(card)
            case events.ToolFinished(call_id=call_id, name=name):
                if call_id not in self.tools:
                    self.consume(events.ToolStarted(call_id, name, "{}"))
                self.tools[call_id].finish(event)
            case events.ContextCompacted():
                self.append(label("Conversation context compacted", "caption"))
