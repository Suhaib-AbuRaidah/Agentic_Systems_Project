# Failure matrix

Each row is a realistic failure, what should happen, and what the test run showed.

"Actual" comes only from tests we ran on branch `product-polish`:
- Windows 11 on a laptop, Python 3.12;
- Ubuntu in WSL mirroring the CI job, Python 3.11.

Command: `uv run pytest -q -m "not live and not volume"`.

| # | Trigger | Expected | Actual | Retry / fallback | What the user sees | Test id |
|---|---|---|---|---|---|---|
| 1 | The model keeps working and never finishes | Run stops at `ARTICRAFT_MAX_TURNS` (100) | Passed: status `error`, error `agent hit max turns limit` | None; the user reruns | **FAIL**, "agent hit max turns limit" | `tests/test_agent_scenarios.py::test_agent_hitting_max_turns_is_a_terminal_error` |
| 2 | The same build keeps failing (4 failed compiles in a row) | Run stops after 3 repair rounds; the last passing file is kept | Passed: stops at the 5th compile, `repair_rounds=3`, names `result/usdz/0000.usdz` | Up to 3 repair rounds with escalating guidance | **FAIL**, "repair cap reached … Kept the last passing version: result/usdz/0000.usdz" | `tests/test_agent_scenarios.py::test_repair_cap_ends_the_run_and_keeps_the_last_passing_version` |
| 3 | Spend passes `ARTICRAFT_MAX_COST_USD` | Run stops before the over-budget reply's tools run | Passed: stops at $1.20 against a $1.00 cap; the pending `write` never ran | None | **FAIL**, "cost cap reached: the run spent $1.2000 …", plus the kept file | `tests/test_agent_scenarios.py::test_cost_cap_stops_the_run_cleanly` |
| 4 | A solver runs past its timeout, or the run is cancelled | Solver process tree stopped, partial result removed | Passed on both OSes (Windows uses a Job Object) | The agent may resubmit a smaller task | Tool result `timed_out: true` | `tests/test_trajectory_synthesis.py::test_tool_timeout_and_cancellation_leave_no_live_worker` |
| 5 | A compile hangs (stuck geometry operation) | Worker and its children stopped at the compile timeout | Passed: both worker and grandchild exit | The agent gets a timeout signal naming the slow phase | Compile error with the phase name | `tests/test_compile.py::test_isolated_process_timeout_cleans_descendants` |
| 6 | The requested cam motion is infeasible for the profile | Cam tool returns contact diagnostics, no saved result | Passed | The agent changes the base circle, roller or law | Tool result with contact diagnostics | `tests/test_cam_synthesis.py::test_cam_tool_returns_contact_diagnostics_for_infeasible_profile` |
| 7 | The model tries to read or run outside its run folder | Rejected with an error; nothing outside the run changes | Passed for `read`, `exec_command` cwd, and solver input paths | None | Tool error "path must stay inside …" | `tests/test_agent_tools.py::test_read_rejects_path_escape`, `::test_exec_command_rejects_cwd_outside_run_dir`, `tests/test_trajectory_synthesis.py::test_tool_rejects_input_path_escape` |
| 8 | The same compile failure repeats | Feedback escalates and names an inspection step | Passed | Repair round (counts toward row 2) | Stronger guidance in `<compile_signals>` | `tests/test_agent_scenarios.py::test_repeat_failure_guidance_escalates_across_compiles` |
| 9 | Geometry or the task changed after a solve (stale synthesis) | Compile refuses the old result | Passed: "task changed" and stale-target errors | The agent re-runs the solver | Compile error asking to re-run synthesis | `tests/test_trajectory_synthesis.py::test_optimized_feedback_requires_matching_rebuilt_tip_and_detects_stale_target`, `tests/test_planar_synthesis.py::test_planar_tool_and_compiler_verify_saved_linkage[usdz-target]` |
| 10 | The model sends malformed tool arguments | Error returned to the model; the run and log keep going | Passed | The model retries the call | Nothing; the error is in the trace | `tests/test_agent_logging.py::test_malformed_tool_arguments_are_reported_without_breaking_logging` |
| 11 | Windows refuses symlinks (default accounts, no Developer Mode) | Run still created, SDK docs reachable | Passed. Before the fix, every run failed with `WinError 1314` (141 tests on this laptop) | Junction, then copy | Nothing; the run works | `tests/test_compile.py::test_create_run_falls_back_when_symlinks_are_refused` |
| 12 | Generated code whitelists its own collision (`allow_overlap`) | Build may pass but must not look clean | Passed: `needs_review=true` with the reason | A human checks the reason | **PASS – needs review: generated code allowed an overlap between base and pin …** | `tests/test_agent_scenarios.py::test_allowed_overlap_marks_the_run_for_review` |

| 13 | The provider drops the connection or returns a transient error | Retry on a new socket up to `ARTICRAFT_*_MAX_ATTEMPTS` (default 4); client errors are not retried; a final failure ends the run | Passed (OpenAI adapter, mocked socket) | Automatic retries | **FAIL**, "model query failed: …" | `tests/test_openai_model.py::test_openai_model_retries_transient_errors_on_a_new_socket`, `::test_openai_model_does_not_retry_client_errors`, `tests/test_agent_harness.py::test_agent_records_model_query_failure` |

Not tested against a real outage: rows 1–13 use scripted models or mocks. The single live run is in [traces/SMOKE_RUN.md](traces/SMOKE_RUN.md): its first compile failed on a runtime error and a later one on a real overlap. Each was repaired within the cap (2 repair rounds).
