"""Re-render a recorded compile's feedback with the current renderer, offline.

Usage: python scripts/rerender_compile_feedback.py <conversation.jsonl> <compile number>

A trace keeps only the rendered text, not the signals behind it. This script
parses the text back into signals and rebuilds each per-pose check name
(``cycle_clear_<a>_<b>_<pose>``) from the block's position: the renderer lists
checks sorted by name, so the n-th block for a pair is pose n. That only holds
when the pair failed at every pose, so the script refuses traces where the
pairs have different counts. Before trusting the result it re-renders without
merging and requires that to match the recorded text byte for byte.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from unittest import mock

from articraft.compiler import feedback
from articraft.compiler.feedback import CompileSignal, CompileSignalBundle

_BLOCK = re.compile(r"^- (FAILURE|WARNING|NOTE) \[(\w+)\] (.*)$")
_PAIR = re.compile(r"pair=\('(\w+)','(\w+)'\)")


def compile_outputs(trace: Path) -> list[str]:
    texts = []
    for line in trace.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record.get("type") != "function_call_output":
            continue
        output = record.get("output")
        output = output if isinstance(output, dict) else json.loads(str(output))
        signals = (output.get("result") or {}).get("compile_signals")
        if isinstance(signals, str):
            texts.append(signals)
    return texts


def parse(text: str) -> tuple[CompileSignalBundle, int]:
    summary = text.split("<summary>\n", 1)[1].split("\n</summary>", 1)[0]
    streak = re.search(r"\nThis is compile failure (\d+) in a row\.", summary)
    summary = re.sub(r"\nThis (failure matches|is compile failure).*", "", summary)
    signals: list[CompileSignal] = []
    position: dict[tuple[str, str], int] = defaultdict(int)
    for tag in ("failures", "warnings", "notes"):
        body = re.search(rf"<{tag}>\n[^\n]*\n(.*?)\n</{tag}>", text, re.S)
        if body is None:
            continue
        blocks: list[list[str]] = []
        for line in body.group(1).split("\n"):
            if _BLOCK.match(line):
                blocks.append([line])
            else:
                blocks[-1].append(line)
        for block in blocks:
            match = _BLOCK.match(block[0])
            assert match is not None
            severity, kind, summary_line = match.groups()
            details = "\n".join(line.removeprefix("  ") for line in block[1:])
            name = None
            pair = _PAIR.match(details)
            if kind == "real_overlap" and pair:
                bodies = (pair[1], pair[2])
                name = f"cycle_clear_{bodies[0]}_{bodies[1]}_{position[bodies]:03d}"
                position[bodies] += 1
            signals.append(
                CompileSignal(
                    severity.lower(),  # type: ignore[arg-type]
                    kind,
                    kind.upper(),
                    summary_line,
                    details,
                    blocking=severity == "FAILURE",
                    source="tests",
                    check_name=name,
                )
            )
    if len(set(position.values())) > 1:
        raise SystemExit(f"pairs failed at different numbers of poses: {dict(position)}")
    bundle = CompileSignalBundle("failure", summary, tuple(signals))
    return bundle, int(streak.group(1)) if streak else 0


def main() -> None:
    trace, number = Path(sys.argv[1]), int(sys.argv[2])
    original = compile_outputs(trace)[number - 1]
    bundle, streak = parse(original)
    with mock.patch.object(feedback, "merge_repeated_signals", lambda signals: signals):
        before = feedback.render_compile_signals(bundle, failure_streak=streak)
    if before != original:
        raise SystemExit("re-rendering without merging does not reproduce the recorded text")
    after = feedback.render_compile_signals(bundle, failure_streak=streak)
    for label, text in (("before", before), ("after", after)):
        size = len(text.encode("utf-8"))
        print(f"{label}: {size:,} bytes, ~{size // 4:,} tokens (bytes / 4)")
    print()
    print(after)


if __name__ == "__main__":
    main()
