"""The run verdict shown in the GUI, the viewer, and at the end of a CLI run.

Read straight from a run's record.json (and, for a failure, the last compile in
conversation.jsonl). Records written before a field existed show "unknown".
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from articraft.agent.record import REVIEW_LABEL

UNKNOWN = "unknown"


RECHECK_NOTE = "Re-checked offline by the full verifier"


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
    tokens: str = UNKNOWN
    # Set for a re-check copy: the grey note and the original run it points back to.
    note: str = ""
    original_run: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["reasons"] = list(self.reasons)
        data["facts"] = self.facts
        return data

    @property
    def facts(self) -> str:
        """Cost, duration, rounds and (when known) model, on one line."""
        parts = [
            f"Cost {self.cost}",
            f"Duration {self.duration}",
            f"Compile rounds {self.compiles}",
            f"Repair rounds {self.repair_rounds}",
        ]
        if self.model != UNKNOWN:
            parts.append(f"Model {self.model}")
        return " · ".join(parts)


def read_record(run_dir: Path) -> dict[str, Any]:
    """A run's raw record dict; missing or unreadable records give an empty dict."""
    try:
        record = json.loads((run_dir / "record.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return record if isinstance(record, dict) else {}


def original_run(run_dir: Path, record: Mapping[str, Any] | None = None) -> Path | None:
    """For a re-check copy, the original agent run it points back to (if it is there)."""
    pointer = (record if record is not None else read_record(run_dir)).get("recheck_of")
    if not isinstance(pointer, str) or not pointer:
        return None
    target = (run_dir / pointer).resolve()
    return target if (target / "record.json").is_file() else None


def read_verdict(run_dir: Path) -> RunVerdict:
    """The verdict of the run in ``run_dir``; a missing or unreadable record is unknown.

    A re-check copy keeps its own verdict but reports the original run's cost,
    duration, rounds and model, with a note pointing back to that run.
    """
    record = read_record(run_dir)
    last_failure = None
    if record.get("status") == "error":
        last_failure = last_compile_failure(run_dir / "conversation.jsonl")
    original = original_run(run_dir, record)
    facts = read_record(original) if original is not None else None
    verdict = verdict_from_record(record, facts=facts, last_failure=last_failure)
    if record.get("recheck_of"):
        name = str((facts or {}).get("run_id") or record["recheck_of"])
        verdict = replace(verdict, note=RECHECK_NOTE, original_run=name)
    return verdict


def verdict_from_record(
    record: Mapping[str, Any],
    *,
    facts: Mapping[str, Any] | None = None,
    last_failure: str | None = None,
) -> RunVerdict:
    """Build the verdict from a raw record dict (not ``Record``, which fills defaults).

    ``facts`` supplies cost, duration, rounds, model and tokens when they come
    from another record (the original run of a re-check copy).
    """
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
    source = facts if facts is not None else record
    usage = source.get("token_usage")
    total = usage.get("total_tokens") if isinstance(usage, Mapping) else None
    return RunVerdict(
        label=label,
        level=level,
        reasons=tuple(reason for reason in reasons if reason),
        cost=money(source.get("cost")),
        duration=_duration(source.get("duration")),
        compiles=_count(source.get("attempts")),
        repair_rounds=_count(source.get("repair_rounds")),
        model=str(source.get("model") or UNKNOWN),
        tokens=f"{total:,}" if isinstance(total, int) else UNKNOWN,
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
    lines.append(f"  {verdict.facts}")
    if verdict.note:
        lines.append(f"  {verdict.note} (original run: {verdict.original_run})")
    return "\n".join(lines)


def money(value: object) -> str:
    """A cost in dollars to 3 decimals, the one format used everywhere (e.g. $0.144)."""
    if not isinstance(value, int | float) or isinstance(value, bool):
        return UNKNOWN
    return f"${value:.3f}"


def _json(value: object) -> dict[str, Any] | None:
    try:
        data = json.loads(str(value))
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _poses(count: int) -> str:
    return "1 pose" if count == 1 else f"{count} poses"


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
