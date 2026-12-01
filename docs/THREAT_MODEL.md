# Threat model

## What is untrusted

- **Generated code.** The LLM writes `main.py` and any helper files. The compile worker runs that code with the user's OS account.
- **`exec_command`.** The LLM can run shell commands in its run folder to inspect and render previews.
- **Model output in general.** Tool arguments can be malformed, paths can try to escape, and the model can try to make a bad build look good.

The model is not malicious by design. It can, however, be steered by a hostile prompt or reference image, or simply make mistakes that look like attacks.

## What is protected

| Asset | Why it matters |
|---|---|
| API keys (`OPENAI_API_KEY` etc., in `.env` or the environment) | Spend and account access |
| Files outside `runs/<id>/` | The user's own work and the repo |
| Verifier integrity | A PASS must mean the motion was checked. Generated code must not be able to weaken the checks silently. |
| Spend | A runaway loop must not drain the account |

## Controls, with tests

| Threat | Control | Test |
|---|---|---|
| Generated code or shell reads API keys from the environment | `child_environment()` removes every `*_API_KEY` variable from compile workers, solvers and `exec_command` ([_child_process.py](../src/articraft/agent/_child_process.py)) | `tests/test_agent_tools.py::test_exec_command_does_not_receive_api_credentials`, `tests/test_compile.py::test_compile_worker_runs_from_run_dir_without_api_credentials` |
| File tools read or write outside the run | `scoped_path()` resolves every path and rejects anything outside the workspace ([_paths.py](../src/articraft/agent/tools/_paths.py)) | `tests/test_agent_tools.py::test_read_rejects_path_escape`, `::test_write_rejects_symlinked_sdk_docs`, `tests/test_trajectory_synthesis.py::test_tool_rejects_input_path_escape` |
| Shell starts outside the run | `exec_command` accepts a `cwd` only inside the workspace | `tests/test_agent_tools.py::test_exec_command_rejects_cwd_outside_run_dir` |
| Generated code whitelists its own collisions | Allowances are copied into `review_reasons`, so the run shows **PASS – needs review** with the reason, never a clean PASS ([compiler/worker.py](../src/articraft/compiler/worker.py) `review_reasons`) | `tests/test_agent_scenarios.py::test_allowed_overlap_marks_the_run_for_review` |
| Generated code crashes or hangs the agent | Each compile runs in a fresh process with a timeout; the whole process tree is stopped (Job Object on Windows, process group on POSIX) | `tests/test_compile.py::test_isolated_process_timeout_cleans_descendants` |
| Stale or swapped solver result | The result carries a digest of its task file; compile rejects a mismatch | `tests/test_trajectory_synthesis.py::test_optimized_feedback_requires_matching_rebuilt_tip_and_detects_stale_target` |
| Runaway spend | `ARTICRAFT_MAX_COST_USD` stops the run; the repair cap and turn limit bound the loop | `tests/test_agent_scenarios.py::test_cost_cap_stops_the_run_cleanly`, `::test_repair_cap_ends_the_run_and_keeps_the_last_passing_version` |
| Secrets in git | `.env` is in `.gitignore`; `.env.example` holds no values | Checked before each commit on `product-polish` |

## Safe-fixture test and residual risk

`tests/test_agent_tools.py::test_sentinel_env_outside_the_run_threat_model` writes a fake `.env` (`OPENAI_API_KEY=sentinel-not-a-real-key`) beside the run folder. Results on Windows and Linux:

- The `read` tool **refuses** the file ("path must stay inside").
- `exec_command` **can read it**: `"$ARTICRAFT_PYTHON" -c "print(open('../../.env').read())"` prints the sentinel.

**Residual risk, accepted for this project:**
- There is no OS sandbox. Generated code and shell commands run with the user's account, so they can read any file that account can read, including the real `.env` in the repo root.
- Environment scrubbing protects keys passed as environment variables. It does not protect a key sitting in a file.

**Mitigations for a user:**
- Keep `.env` out of the folder tree where runs are stored, or export the key in the shell instead of using `.env`.
- Set `ARTICRAFT_MAX_COST_USD`.
- Rotate a key that was used with untrusted prompts.

A container or OS sandbox would close this gap; it is out of scope for this course project. If one is added, the sentinel test's final assertion should be flipped.

## Human control

Spending money is a human decision:
- the live model runs only when the user supplies a key;
- the user sets the cost cap.

Accepting a **PASS – needs review** result is also a human decision: the tool lists the reasons and does not accept on the user's behalf. Revisions never overwrite a past run.
