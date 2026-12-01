"""Reading the run verdict from record.json, for the GUI, viewer, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from articraft import app
from articraft.agent.record import REVIEW_LABEL
from articraft.verdict import format_block, read_verdict, verdict_from_record

# The fields an upstream (pre-verdict) record had.
OLD_RECORD = {
    "run_id": "old-run",
    "status": "success",
    "attempts": 2,
    "error": "",
    "result": "result/usdz/0001.usdz",
    "cost": 0.05,
    "token_usage": {"total_tokens": 1000},
}


def write_run(tmp_path: Path, record: dict, conversation: list[dict] | None = None) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    (run / "record.json").write_text(json.dumps(record), encoding="utf-8")
    if conversation is not None:
        lines = "\n".join(json.dumps(row) for row in conversation)
        (run / "conversation.jsonl").write_text(lines + "\n", encoding="utf-8")
    return run


def test_old_record_without_new_fields_shows_unknown(tmp_path: Path) -> None:
    verdict = read_verdict(write_run(tmp_path, OLD_RECORD))

    assert verdict.label == "PASS (review status unknown)"
    assert verdict.level == "unknown"
    assert verdict.duration == verdict.repair_rounds == verdict.model == "unknown"
    assert verdict.compiles == "2"
    assert verdict.cost == "$0.050"


def test_missing_or_broken_record_does_not_crash(tmp_path: Path) -> None:
    assert read_verdict(tmp_path / "absent").label == "UNKNOWN"
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "record.json").write_text("{not json", encoding="utf-8")
    verdict = read_verdict(broken)
    assert verdict.level == "unknown"
    assert verdict.cost == verdict.compiles == "unknown"


def test_clean_pass_has_no_reasons_and_formats_the_facts(tmp_path: Path) -> None:
    record = OLD_RECORD | {
        "duration": 822.46,
        "repair_rounds": 2,
        "needs_review": False,
        "review_reasons": [],
        "model": "gpt-6-luna",
        "cost": 0.12789,
        "attempts": 5,
    }
    verdict = read_verdict(write_run(tmp_path, record))

    assert (verdict.label, verdict.level, verdict.reasons) == ("PASS", "pass", ())
    assert verdict.duration == "13m 42s"
    assert verdict.cost == "$0.128"
    assert verdict.model == "gpt-6-luna"
    assert format_block(verdict).splitlines() == [
        "Verdict: PASS",
        "  cost $0.128 · duration 13m 42s · compiles 5 · repair rounds 2 · model gpt-6-luna",
    ]


def test_review_reasons_become_plain_english_lines() -> None:
    record = OLD_RECORD | {
        "needs_review": True,
        "review_reasons": [
            "verifier diagnostic: Cycle overlap at cycle state 3",
            "verifier diagnostic: Cycle overlap at cycle state 9",
            "verifier diagnostic: Cycle overlap at cycle state 17",
            "generated code allowed an overlap between base and pin: press fit",
            "generated code allowed an isolated part: crank",
            "USDZ output without a solver re-check or Chrono solve: motion was checked only "
            "by independent joint sweeps",
        ],
    }
    verdict = verdict_from_record(record)

    assert (verdict.label, verdict.level) == (REVIEW_LABEL, "review")
    assert verdict.reasons == (
        "Parts collide at 3 poses in the cycle.",
        'The generated code declared the overlap between base and pin intentional ("press fit"). '
        "Check it.",
        "Motion was only checked one joint at a time; no solver or physics check confirmed the "
        "full motion.",
        "The generated code allowed crank to float unattached. Check that crank is connected.",
    )


def test_failure_reads_the_record_error_and_the_last_failed_compile(tmp_path: Path) -> None:
    signals = (
        "<compile_signals>\n<summary>\nstatus=failure failures=469 warnings=1 notes=3\n"
        "Primary issue: A mesh check found overlapping parts.\n</summary>\n"
        "- FAILURE [real_overlap] pair=('ground','slider') shape_a='rail'\n</compile_signals>"
    )
    conversation = [
        {"role": "user", "content": "build a slider-crank"},
        {
            "type": "function_call_output",
            "call_id": "c1",
            "output": json.dumps({"result": {"status": "error", "compile_signals": signals}}),
        },
    ]
    record = OLD_RECORD | {
        "status": "error",
        "result": "",
        "error": "repair cap reached: 4 compiles failed in a row; the limit is 3 repair rounds "
        "(ARTICRAFT_MAX_REPAIR_ROUNDS). No version passed the verifier.",
        "repair_rounds": 3,
    }
    verdict = read_verdict(write_run(tmp_path, record, conversation))

    assert (verdict.label, verdict.level) == ("FAIL", "fail")
    assert verdict.reasons == (
        "Stopped after 4 failed builds in a row (repair limit). No version passed the checks.",
        "Last build: parts collide (ground and slider) in 469 checks.",
    )


@pytest.mark.parametrize(
    ("error", "line"),
    [
        ("agent hit max turns limit", "Ran out of turns before finishing."),
        (
            "cost cap reached: the run spent $1.6000, over the $1.50 limit (X). "
            "Kept the last passing version: result/usdz/0002.usdz",
            "Stopped at the spending limit: spent $1.6000 of $1.50. "
            "The last passing version is kept: result/usdz/0002.usdz.",
        ),
        ("", "The run failed without a recorded reason."),
    ],
)
def test_failure_reasons_are_plain_english(error: str, line: str) -> None:
    verdict = verdict_from_record({"status": "error", "error": error})
    assert verdict.reasons == (line,)


def test_cli_prints_the_verdict_block_at_the_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = write_run(tmp_path, OLD_RECORD | {"needs_review": False, "model": "gpt-6-luna"})
    app._print_result({"status": "success", "run": str(run), "result": "result/usdz/0001.usdz"})

    output = capsys.readouterr().out.splitlines()
    assert output[-2:] == [
        "Verdict: PASS",
        "  cost $0.050 · duration unknown · compiles 2 · repair rounds unknown · model gpt-6-luna",
    ]
