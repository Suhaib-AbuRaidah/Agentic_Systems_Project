"""Reading the run verdict from record.json, for the GUI, viewer, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from articraft import app
from articraft.agent.record import REVIEW_LABEL
from articraft.verdict import (
    BASELINE_LABEL,
    BASELINE_REASON,
    FROM_RECHECK_NOTE,
    format_block,
    read_verdict,
    run_mode,
    verdict_from_record,
)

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
    run.mkdir(parents=True)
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
        "  Cost $0.128 · Duration 13m 42s · Compile rounds 5 · Repair rounds 2 · Model gpt-6-luna",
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
        "  Cost $0.050 · Duration unknown · Compile rounds 2 · Repair rounds unknown · Model gpt-6-luna",
    ]


def test_unknown_model_is_hidden() -> None:
    verdict = verdict_from_record(OLD_RECORD | {"needs_review": False})
    assert "Model" not in verdict.facts
    assert "model" not in format_block(verdict).lower()


def test_recheck_copy_reports_the_original_runs_facts(tmp_path: Path) -> None:
    original = tmp_path / "copy" / "original"
    original.mkdir(parents=True)
    (original / "record.json").write_text(
        json.dumps(
            OLD_RECORD
            | {
                "run_id": "20261201-183339-four-bar",
                "cost": 0.043,
                "duration": 329.4,
                "attempts": 3,
                "repair_rounds": 1,
                "token_usage": {"total_tokens": 812_345},
            }
        ),
        encoding="utf-8",
    )
    recheck = {
        "run_id": "recheck",
        "status": "success",
        "attempts": 1,
        "cost": 0.0,
        "needs_review": True,
        "review_reasons": ["numeric condition not demonstrated: no solved motion to measure"],
        "recheck_of": "original",
    }
    (tmp_path / "copy" / "record.json").write_text(json.dumps(recheck), encoding="utf-8")

    verdict = read_verdict(tmp_path / "copy")

    assert verdict.level == "review"  # the re-check's own verdict
    assert (verdict.cost, verdict.duration, verdict.compiles, verdict.repair_rounds) == (
        "$0.043",
        "5m 29s",
        "3",
        "1",
    )
    assert verdict.tokens == "812,345"
    assert verdict.note == "Re-checked offline by the full verifier"
    assert verdict.link_label == "original run"
    assert verdict.link_name == "20261201-183339-four-bar"
    assert format_block(verdict).endswith(
        "Re-checked offline by the full verifier (original run: 20261201-183339-four-bar)"
    )


def test_costs_use_three_decimals_everywhere() -> None:
    assert verdict_from_record({"status": "error", "cost": 0.0001}).cost == "$0.000"
    assert verdict_from_record({"status": "error", "cost": 0.14397}).cost == "$0.144"


BASELINE_PASS = OLD_RECORD | {
    "run_id": "20261201-183339-baseline-four-bar",
    "needs_review": False,
    "review_reasons": [],
    "cost": 0.043,
    "mode": "baseline",
}
FULL_PROMPT = {"role": "system", "content": "... `synthesize_planar_mechanism` ..."}
BASELINE_PROMPT = {"role": "system", "content": "... no synthesis tools here ..."}


def test_baseline_pass_is_labelled_as_an_unverified_self_check(tmp_path: Path) -> None:
    verdict = read_verdict(write_run(tmp_path, BASELINE_PASS))

    assert verdict.label == BASELINE_LABEL == "PASS (baseline self-check, not verified)"
    assert verdict.level == "unknown"  # the grey badge
    assert verdict.reasons == (BASELINE_REASON,)
    assert format_block(verdict).startswith(f"Verdict: {BASELINE_LABEL}")


def test_baseline_failure_stays_a_failure(tmp_path: Path) -> None:
    record = BASELINE_PASS | {"status": "error", "error": "agent hit max turns limit"}
    assert read_verdict(write_run(tmp_path, record)).label == "FAIL"


def test_run_mode_is_read_from_the_record_or_the_system_prompt(tmp_path: Path) -> None:
    legacy = {k: v for k, v in BASELINE_PASS.items() if k != "mode"}
    assert run_mode(write_run(tmp_path / "a", BASELINE_PASS)) == "baseline"
    assert run_mode(write_run(tmp_path / "b", legacy, [BASELINE_PROMPT])) == "baseline"
    assert run_mode(write_run(tmp_path / "c", legacy, [FULL_PROMPT])) == "full"
    # Before the review check there was no baseline mode: unknown, not baseline.
    assert run_mode(write_run(tmp_path / "d", OLD_RECORD, [BASELINE_PROMPT])) == ""
    assert run_mode(write_run(tmp_path / "e", legacy)) == ""  # no conversation


def _recheck(folder: Path, pointer: str, **fields: object) -> Path:
    folder.mkdir(parents=True)
    record = {"run_id": folder.name, "status": "success", "recheck_of": pointer} | fields
    (folder / "record.json").write_text(json.dumps(record), encoding="utf-8")
    return folder


def test_baseline_run_shows_the_verdict_of_its_full_recheck(tmp_path: Path) -> None:
    # The run_eval.py layout: runs/eval/baseline/<run> and runs/eval/check/<task>-baseline.
    runs = tmp_path / "eval"
    run = write_run(runs / "baseline", BASELINE_PASS)
    recheck = _recheck(
        runs / "check" / "fourbar_swing-baseline",
        "../../baseline/run",
        needs_review=True,
        review_reasons=["numeric condition not demonstrated: no solved motion to measure"],
    )
    write_run(runs / "full", BASELINE_PASS | {"mode": "full"})  # unrelated run nearby

    verdict = read_verdict(run)

    assert (verdict.label, verdict.level) == (REVIEW_LABEL, "review")
    assert verdict.reasons == (
        "The required motion number could not be measured: no solved motion.",
    )
    assert verdict.cost == "$0.043"  # facts still come from the baseline run itself
    assert verdict.note == FROM_RECHECK_NOTE
    assert (verdict.link_label, verdict.link_name) == ("re-check", "fourbar_swing-baseline")
    assert Path(verdict.link_path) == recheck.resolve()
    assert format_block(verdict).endswith(f"{FROM_RECHECK_NOTE} (re-check: fourbar_swing-baseline)")


def test_baseline_run_kept_inside_its_recheck_finds_it(tmp_path: Path) -> None:
    recheck = _recheck(tmp_path / "copy", "original", status="error", error="repair cap")
    original = recheck / "original"
    original.mkdir()
    (original / "record.json").write_text(json.dumps(BASELINE_PASS), encoding="utf-8")

    verdict = read_verdict(original)

    assert verdict.label == "FAIL"
    assert verdict.link_name == "copy"


def test_shipped_baseline_demo_run_shows_its_recheck() -> None:
    demo = Path(__file__).resolve().parents[1] / "docs" / "demo_runs"
    original = demo / "review_fourbar_baseline_recheck" / "original"

    assert run_mode(original) == "baseline"  # inferred: the record predates the mode field
    verdict = read_verdict(original)
    assert verdict.label == REVIEW_LABEL
    assert verdict.link_name == "review_fourbar_baseline_recheck"
