"""The run verdict shown in the GUI, the viewer, and at the end of a CLI run.

Read straight from a run's record.json (and, for a failure, the last compile in
conversation.jsonl). Records written before a field existed show "unknown".
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from articraft.agent.record import REVIEW_LABEL

UNKNOWN = "unknown"


@dataclass(frozen=True)
class RunVerdict:
    """One run's verdict, ready to display."""

    label: str
    level: str  # pass | review | fail | unknown
    reasons: tuple[str, ...]
    cost: str
    duration: str
    compiles: str
    repair_rounds: str
    model: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["reasons"] = list(self.reasons)
        return data


def read_verdict(run_dir: Path) -> RunVerdict:
    """The verdict of the run in ``run_dir``; a missing or unreadable record is unknown."""
    try:
        record = json.loads((run_dir / "record.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        record = {}
    if not isinstance(record, dict):
        record = {}
    last_failure = None
    if record.get("status") == "error":
        last_failure = last_compile_failure(run_dir / "conversation.jsonl")
    return verdict_from_record(record, last_failure=last_failure)


def verdict_from_record(
    record: Mapping[str, Any], *, last_failure: str | None = None
) -> RunVerdict:
    """Build the verdict from a raw record dict (not ``Record``, which fills defaults)."""
    status = record.get("status")
    review = record.get("review_reasons")
    needs_review = record.get("needs_review")
    if status == "success":
        if needs_review is True:
            label, level = REVIEW_LABEL, "review"
            reasons = plain_reasons(review if isinstance(review, list) else [])
        elif needs_review is False:
            label, level, reasons = "PASS", "pass", []
        else:
            label, level = "PASS (review status unknown)", "unknown"
            reasons = ["This run was recorded before the review check existed."]
    elif status == "error":
        label, level = "FAIL", "fail"
        reasons = [plain_failure(str(record.get("error") or ""))]
        if last_failure:
            reasons.append(last_failure)
    else:
        label, level = (str(status).upper() if status else "UNKNOWN"), "unknown"
        reasons = [] if status else ["No verdict was recorded for this run."]
    return RunVerdict(
        label=label,
        level=level,
        reasons=tuple(reason for reason in reasons if reason),
        cost=_money(record.get("cost")),
        duration=_duration(record.get("duration")),
        compiles=_count(record.get("attempts")),
        repair_rounds=_count(record.get("repair_rounds")),
        model=str(record.get("model") or UNKNOWN),
    )


def plain_reasons(reasons: Iterable[str]) -> list[str]:
    """Turn verifier review reasons into one plain-English line each."""
    lines: list[str] = []
    cycle = chrono = 0
    isolated: list[str] = []
    for raw in reasons:
        text = str(raw)
        diagnostic = text.removeprefix("verifier diagnostic: ")
        if diagnostic.startswith("Cycle overlap at"):
            cycle += 1
        elif diagnostic.startswith("Chrono motion overlap at"):
            chrono += 1
        elif match := re.fullmatch(r"(\d+) more overlap/separation findings", diagnostic):
            cycle += int(match.group(1))
        elif text.startswith("generated code allowed an isolated part: "):
            isolated.append(text.split(": ", 1)[1])
        elif match := re.match(
            r"generated code allowed an overlap between (.+?) and (.+?): (.*)", text
        ):
            part_a, part_b, why = match.groups()
            lines.append(
                f"The generated code declared the overlap between {part_a} and {part_b} "
                f'intentional ("{why}"). Check it.'
            )
        elif text.startswith("articulation sweep skipped"):
            lines.append("Joint motion was not checked for collisions.")
        elif text.startswith("USDZ output without a solver re-check"):
            lines.append(
                "Motion was only checked one joint at a time; no solver or physics check "
                "confirmed the full motion."
            )
        elif text.startswith("numeric condition not demonstrated"):
            lines.append("The required motion number could not be measured: no solved motion.")
        elif text.startswith("verifier diagnostic: ") and "separat" in diagnostic.lower():
            lines.append("A joint pulls a part away from its parent when it moves.")
        elif text.startswith("verifier diagnostic: "):
            lines.append("Parts overlap in the rest pose.")
        else:
            lines.append(text)
    if cycle:
        lines.insert(0, f"Parts collide at {_poses(cycle)} in the cycle.")
    if chrono:
        lines.insert(0, f"Parts collide at {_poses(chrono)} solved by Chrono.")
    if isolated:
        names = ", ".join(isolated)
        verb = "is" if len(isolated) == 1 else "are"
        lines.append(
            f"The generated code allowed {names} to float unattached. Check that {names} "
            f"{verb} connected."
        )
    return lines


def plain_failure(error: str) -> str:
    """One plain-English line for why a run failed."""
    if not error:
        return "The run failed without a recorded reason."
    if match := re.match(r"repair cap reached: (\d+) compiles failed in a row", error):
        line = f"Stopped after {match.group(1)} failed builds in a row (repair limit)."
    elif match := re.match(
        r"cost cap reached: the run spent \$([\d.]+), over the \$([\d.]+)", error
    ):
        line = f"Stopped at the spending limit: spent ${match.group(1)} of ${match.group(2)}."
    elif error == "agent hit max turns limit":
        return "Ran out of turns before finishing."
    elif error == "generation cancelled":
        return "Cancelled before it finished."
    elif error.startswith("model query failed: "):
        return "The model service failed: " + _clip(error.removeprefix("model query failed: "))
    elif error.startswith("agent stopped without a visible final response"):
        return "The agent stopped without finishing."
    else:
        return _clip(error)
    if match := re.search(r"Kept the last passing version: (\S+)", error):
        line += f" The last passing version is kept: {match.group(1)}."
    elif "No version passed" in error:
        line += " No version passed the checks."
    return line


def last_compile_failure(conversation: Path) -> str | None:
    """A plain line for the run's final failed compile, if the trace has one."""
    try:
        text = conversation.read_text(encoding="utf-8")
    except OSError:
        return None
    last = None
    for line in text.splitlines():
        if '"function_call_output"' not in line or "compile_signals" not in line:
            continue
        try:
            output = json.loads(line).get("output")
        except ValueError:
            continue
        payload = output if isinstance(output, dict) else _json(output)
        signals = (payload or {}).get("result", {}).get("compile_signals")
        if isinstance(signals, str):
            last = signals
    if not last or "status=failure" not in last:
        return None
    failures = re.search(r"failures=(\d+)", last)
    count = int(failures.group(1)) if failures else 0
    pair = re.search(r"pair=\('([^']+)','([^']+)'\)", last)
    if "overlapping parts" in last:
        where = f" ({pair.group(1)} and {pair.group(2)})" if pair else ""
        return f"Last build: parts collide{where} in {count} checks."
    primary = re.search(r"Primary issue: (.+)", last)
    return "Last build failed: " + _clip(primary.group(1) if primary else "see the trace")


def format_block(verdict: RunVerdict) -> str:
    """The short verdict block printed at the end of a CLI run."""
    lines = [f"Verdict: {verdict.label}"]
    lines += [f"  - {reason}" for reason in verdict.reasons]
    lines.append(
        f"  cost {verdict.cost} · duration {verdict.duration} · compiles {verdict.compiles} · "
        f"repair rounds {verdict.repair_rounds} · model {verdict.model}"
    )
    return "\n".join(lines)


def _json(value: object) -> dict[str, Any] | None:
    try:
        data = json.loads(str(value))
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _poses(count: int) -> str:
    return "1 pose" if count == 1 else f"{count} poses"


def _money(value: object) -> str:
    if not isinstance(value, int | float) or isinstance(value, bool):
        return UNKNOWN
    return f"${value:.4f}" if value < 0.01 else f"${value:.3f}"


def _duration(value: object) -> str:
    if not isinstance(value, int | float) or isinstance(value, bool) or value <= 0:
        return UNKNOWN
    minutes, seconds = divmod(round(value), 60)
    return f"{minutes}m {seconds:02d}s" if minutes else f"{seconds}s"


def _count(value: object) -> str:
    if not isinstance(value, int) or isinstance(value, bool):
        return UNKNOWN
    return str(value)


def _clip(text: str, limit: int = 200) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"
